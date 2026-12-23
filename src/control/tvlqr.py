"""OPTIMIZACION DE TRAYECTORIAS (iLQR) + TVLQR sobre el modelo de servo identificado. Biblioteca + comparacion en SIMULACION (no toca el robot).

  ./py.sh control/tvlqr.py [--casillas d3 d5 b2 g6] [--plantas 30]          # compara 'actual', 'base' y 'tvlqr' contra plantas perturbadas

1) referencia: tramos cartesianos de tasks.py muestreados a --hz y convertidos a q_ref por IK.
2) iLQR: busca las ORDENES u*(k) que, pasadas por el modelo (retardo, zona muerta, caida por gravedad, limite de velocidad), siguen la referencia en milimetros del TCP.
3) TVLQR: linealiza sobre (x*,u*) con x = [q, u(k-1), u(k-2), z_servo, integral] y control du; Riccati hacia atras -> K(k).
   En linea:  du = du* - K(k) (x - x*)  ;  u = u(k-1) + du."""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config
from controller import ClosedLoopController, Segment, JointSegment, ArcSegment
from chess_board import Board
import servo_model as SM

N = 5; NX = 30; DT = 1.0 / 30      # x = [q, u(k-1), u(k-2), z_servo, du(k-1), du(k-2)]
STALL_DEG, STALL_S = 4.0, 0.4      # anti-windup: junta a mas de STALL_DEG de lo previsto durante STALL_S -> bloqueada: dejar de empujar
RATE = 0.55            # rad/s maximos enviados a los servos (como --max_rate en las jugadas buenas)


# ------------------------------------------------------------------ cache en disco
CACHE = Path(__file__).resolve().parent.parent / "reports/tvlqr/cache"      # se puede borrar entero en cualquier momento


def _key(*objs):
    """huella de TODO lo que determina el resultado: datos numericos, pesos y el propio codigo (si cambia algo, la clave cambia y se recalcula)."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for f in ("tvlqr.py", "servo_model.py", "so101_kin.py", "../../configs/config.yaml", "../../hardware/model/so101_robonine.xml"): h.update((here / f).read_bytes())
    def add(o):
        if isinstance(o, np.ndarray): h.update(str(o.shape).encode()); h.update(np.ascontiguousarray(np.round(o.astype(float), 9)).tobytes())
        elif isinstance(o, dict): [(h.update(str(k).encode()), add(o[k])) for k in sorted(o)]
        elif isinstance(o, (list, tuple)): [add(x) for x in o]
        else: h.update(repr(o).encode())
    add(objs); return h.hexdigest()[:24]


def _cached(name, key, compute):
    """compute() -> dict de arrays. Guarda en reports/tvlqr/cache/<name>_<key>.npz (escritura atomica)."""
    f = CACHE / f"{name}_{key}.npz"
    if f.exists():
        try:
            with np.load(f) as z: return {k: z[k] for k in z.files}
        except Exception: pass
    d = compute(); CACHE.mkdir(parents=True, exist_ok=True); tmp = CACHE / f".{name}_{key}.{os.getpid()}.npz"
    np.savez(tmp, **d); os.replace(tmp, f); return d


# ------------------------------------------------------------------ referencia
class Reference:
    """tramos [(segmento, factor_de_velocidad)] -> muestras a DT: p, v, z, x, q, tau, etiqueta."""
    def __init__(self, kin, segs, q_start, dt=DT, hold_s=0.8):
        P, V, Z, X, L = [], [], [], [], []
        for seg, sp in segs:
            n = int(np.ceil(seg.T / sp / dt))
            for i in range(n):
                p, v, z, x = seg.sample(min((i + 1) * dt * sp, seg.T))
                P.append(p); V.append(v * sp); Z.append(z); X.append(x); L.append(seg.label)
        for _ in range(int(hold_s / dt)):
            P.append(P[-1]); V.append(0 * V[-1]); Z.append(Z[-1]); X.append(X[-1]); L.append(L[-1])
        self.kin, self.dt, self.segs = kin, dt, segs
        self.p, self.v, self.z, self.x, self.label = np.array(P), np.array(V), np.array(Z), X, L
        def solve():
            q = np.array(q_start, float); Q = []
            for k in range(len(P)):
                q, info = kin.ik(P[k], Z[k], X[k], q0=q, max_iters=60, margin=0.02)
                if info["pos_err_m"] > 0.003: raise RuntimeError(f"referencia sin IK en la muestra {k} ({L[k]}): error {info['pos_err_m']*1000:.1f} mm")
                Q.append(q.copy())
            return dict(q=np.array(Q))
        self.q = _cached("ik", _key(self.p, self.z, np.array([x if x is not None else np.zeros(3) for x in X], float), np.array(q_start, float)), solve)["q"]; self.q0 = np.array(q_start, float)
        self.tau = SM.gravity_torque(kin, self.q); self.n = len(P)


# ------------------------------------------------------------------ modelo de diseno (suave, sin limite de aceleracion)
def _weights(delay):
    """pesos de (u_k, u_k-1, u_k-2) para un retardo fraccionario (saturado a 2 ciclos)."""
    d = np.clip(delay, 0, 2.0); W = np.zeros((3, N))
    for j in range(N):
        n = min(int(d[j]), 1); f = d[j] - n; W[n, j] += 1 - f; W[n + 1, j] += f
    return W


def own_integral(P):
    """juntas en las que integramos NOSOTROS: las que no integra ya el servo (dos integradores en cascada oscilan)."""
    return (P["ki"] == 0) & (P.get("servo_i", np.zeros(N)) == 0)


def smooth_terms(w):
    """penalizacion de ACELERACION (du - d1) y JERK (du - 2 d1 + d2) de la orden: coste = r'r con r = Mx x + Mu du  -> matrices (Hxx, Hux, Huu) del coste r'r."""
    Mx = np.zeros((2 * N, NX)); Mu = np.zeros((2 * N, N)); I = np.eye(N); a = np.sqrt(w.get("acc", 0.0)); j = np.sqrt(w.get("jerk", 0.0))
    Mu[:N] = a * I; Mx[:N, 20:25] = -a * I
    Mu[N:] = j * I; Mx[N:, 20:25] = -2 * j * I; Mx[N:, 25:30] = j * I
    return Mx.T @ Mx, Mu.T @ Mx, Mu.T @ Mu, Mx, Mu


def dyn(P, W, x, du, tau, dt, linear=False, soft=0.12):
    """x=[q,u1,u2,z,d1,d2] -> x+, A(NXxNX), B(NXx5). Mismos subpasos que la planta (integrador z incluido); zona muerta DURA redondeada solo en las esquinas (ancho soft*db).
    linear=True: derivadas fuera de la zona muerta (para el TVLQR)."""
    q, u1, u2, z, d1 = x[:5], x[5:10], x[10:15], x[15:20], x[20:25]
    u = u1 + du; ue = W[0] * u + W[1] * u1 + W[2] * u2
    db = np.maximum(P["db"], 1e-4); s = soft * db; h = dt / SM.SUB
    qs = q.copy(); zs = z.copy()
    dq = np.array([np.ones(N), np.zeros(N), np.zeros(N)])                    # sensibilidades de qs respecto a (q, ue, z)
    dz = np.array([np.zeros(N), np.zeros(N), np.ones(N)])                    # idem de zs
    E_ue = np.array([np.zeros(N), np.ones(N), np.zeros(N)])
    for _ in range(SM.SUB):
        zn = zs + P["ki"] * (ue - qs) * h; free = (np.abs(zn) < P["zmax"]) | (P["ki"] == 0)
        dz = (dz + P["ki"] * h * (E_ue - dq)) * free
        zs = np.clip(zn, -P["zmax"], P["zmax"])
        e = ue - qs + zs + P["c0"] + P["c1"] * tau
        r1, r2 = np.sqrt((e - db) ** 2 + s ** 2), np.sqrt((e + db) ** 2 + s ** 2)
        ee = 0.5 * ((e - db) + r1) + 0.5 * ((e + db) - r2)                  # max(e-db,0) + min(e+db,0) suavizado
        dee = 0.5 * (1 + (e - db) / r1) + 0.5 * (1 - (e + db) / r2)
        g = P["a"] * ee / P["vmax"]; den = 1 + g ** 8
        v = P["vmax"] * g / den ** 0.125; dv = P["a"] * dee / den ** 1.125
        if linear: dv = P["a"].copy()
        k = np.minimum(h * dv, 0.95)
        qs = qs + h * v; dq = dq + k * (E_ue - dq + dz)
    xn = np.r_[qs, u, u1, zs, du, d1]
    A = np.zeros((NX, NX)); B = np.zeros((NX, N)); I = np.eye(N)
    for row, dd in ((0, dq), (15, dz)):
        A[row:row + 5, :5] = np.diag(dd[0]); A[row:row + 5, 5:10] = np.diag(dd[1] * (W[0] + W[1])); A[row:row + 5, 10:15] = np.diag(dd[1] * W[2])
        A[row:row + 5, 15:20] = np.diag(dd[2]); B[row:row + 5] = np.diag(dd[1] * W[0])
    A[5:10, 5:10] = I; B[5:10] = I; A[10:15, 5:10] = I; B[20:25] = I; A[25:30, 20:25] = I
    return xn, A, B


def _task_cost(kin, ref, k, q, w):
    """coste cartesiano Gauss-Newton en q: -> c, grad(5), hess(5x5). Unidades: mm y grados."""
    p, R = kin.fk(q); Jp, Jr = kin.jac(q)
    zr = ref.z[k]; ep = (p - ref.p[k]) * 1000.0
    u = ref.p[k][:2] / (np.linalg.norm(ref.p[k][:2]) + 1e-9); rad = np.r_[u, 0.0]
    lift = ref.label[k].startswith(("ascenso", "descenso"))
    Wp = w["pos"] * (np.eye(3) + (w["radial"] if lift else 0.0) * np.outer(rad, rad))
    Jm = Jp * 1000.0
    za = R[:, 2]; ea = np.degrees(np.cross(zr, za)); Pz = np.eye(3) - np.outer(za, za); Ja = np.degrees(Pz @ Jr)
    eq = q - ref.q[k]                                                   # anclaje suave a la q de referencia (fija el giro libre / roll)
    c = ep @ Wp @ ep + w["ang"] * ea @ ea + w["q"] * eq @ eq
    g = 2 * (Jm.T @ Wp @ ep + w["ang"] * Ja.T @ ea + w["q"] * eq)
    H = 2 * (Jm.T @ Wp @ Jm + w["ang"] * Ja.T @ Ja + w["q"] * np.eye(5))
    return c, g, H


HOLDS = ("cerrar", "soltar")       # instantes de precision: agarre y suelta
WEIGHTS = dict(pos=1.0, radial=3.0, ang=0.05, q=200.0, du=2.0e4, lead=50.0, acc=0.0, jerk=0.0, hold=1.0, rest=1.0, arrive=1.0, pre_s=0.4)


def time_weights(ref, w):
    """pesos VARIABLES EN EL TIEMPO.  Q(t): multiplicador del error de posicion = w['hold'] en agarre/suelta y en los ultimos pre_s segundos de la llegada (normalizacion 1/e_adm^2: hold=11 equivale a admitir 0.3 mm).
    Condiciones intermedias (como penalizacion): w['arrive'] multiplica ademas el nodo en que empieza y el nodo en que termina cada pausa (psi_j: llegar y seguir ahi); w['rest'] multiplica el coste de mover la orden durante la pausa (reposo).
    -> (mult_Q (n+1,), mult_R (n+1,))"""
    n = ref.n; hold = np.array([l in HOLDS for l in ref.label] + [False]); mQ = np.ones(n + 1); mR = np.ones(n + 1); pre = int(round(w.get("pre_s", 0.0) / ref.dt))
    for k in np.nonzero(hold[1:] & ~hold[:-1])[0] + 1:                       # primera muestra de cada pausa
        mQ[max(k - pre, 0):k] = np.maximum(mQ[max(k - pre, 0):k], np.linspace(1.0, w.get("hold", 1.0), k - max(k - pre, 0)))
    mQ[hold] = w.get("hold", 1.0); mR[hold] = w.get("rest", 1.0)
    for k in np.nonzero(hold[1:] != hold[:-1])[0]:
        node = k + 1 if hold[k + 1] else k
        mQ[node] *= w.get("arrive", 1.0)
    return mQ, mR


def optimize(kin, ref, P, w=WEIGHTS, iters=25, verbose=False):
    """iLQR -> dict(x (n+1,15), du (n,5), coste)."""
    n, dt = ref.n, ref.dt; W = _weights(P["delay"]); mQ, mR = time_weights(ref, w)
    droop = np.where(P["ki"] > 0, 0.0, P["c0"] + P["c1"] * ref.tau)        # con integrador la caida la cancela el servo
    vel = np.gradient(ref.q, dt, axis=0); a_ = np.minimum(n - 1, np.arange(n) + 1)
    u_init = ref.q[a_] - droop + P["db"] * np.tanh(vel[a_] / 0.01) + vel[a_] / P["a"]
    u0 = SM.command_for(P, ref.q0, ref.tau[0])
    x0 = np.r_[ref.q0, u0, u0, SM.steady_z(P, ref.tau[0]) * np.ones(N), np.zeros(2 * N)]
    Sxx, Sux, Suu, Mx, Mu = smooth_terms(w)
    du = np.diff(np.vstack([x0[5:10], u_init]), axis=0)

    def stage(k, x, d):
        j = max(k - 1, 0)
        c, g, H = _task_cost(kin, ref, j, x[:5], {**w, "pos": w["pos"] * mQ[j]})
        gx = np.zeros(NX); Hx = np.zeros((NX, NX)); gx[:5] = g; Hx[:5, :5] = H
        if d is None: return c, gx, Hx
        lead = x[5:10] - ref.q[k] + droop[k]
        rs = Mx @ x + Mu @ d
        c += w["du"] * mR[k] * d @ d + w["lead"] * lead @ lead + rs @ rs
        gx[5:10] += 2 * w["lead"] * lead; Hx[5:10, 5:10] += 2 * w["lead"] * np.eye(5)
        gx += 2 * Mx.T @ rs; Hx += 2 * Sxx
        return c, gx, Hx

    def rollout(du_, K=None, kf=None, xs_old=None, alpha=0.0, soft=0.12):
        xs = np.empty((n + 1, NX)); xs[0] = x0; new = du_.copy(); J = 0.0
        for k in range(n):
            if K is not None: new[k] = du_[k] + alpha * kf[k] + K[k] @ (xs[k] - xs_old[k])
            J += stage(k, xs[k], new[k])[0]
            xs[k + 1] = dyn(P, W, xs[k], new[k], ref.tau[k], dt, soft=soft)[0]
        J += stage(n, xs[n], None)[0]
        return xs, new, J

    mu = 1e-3
    for soft, it in [(sf, i) for sf in (0.8, 0.35, 0.12) for i in range(iters)]:
        if it == 0: xs, du, J = rollout(du, soft=soft); mu = 1e-3; stop = False
        if stop: continue
        _, Vx, Vxx = stage(n, xs[n], None); K = np.empty((n, N, NX)); kf = np.empty((n, N))
        for k in range(n - 1, -1, -1):
            _, A, B = dyn(P, W, xs[k], du[k], ref.tau[k], dt, soft=soft)
            _, lx, lxx = stage(k, xs[k], du[k])
            Qx = lx + A.T @ Vx; Qu = 2 * w["du"] * mR[k] * du[k] + 2 * Mu.T @ (Mx @ xs[k] + Mu @ du[k]) + B.T @ Vx
            Qxx = lxx + A.T @ Vxx @ A; Quu = 2 * w["du"] * mR[k] * np.eye(N) + 2 * Suu + B.T @ Vxx @ B + mu * np.eye(N); Qux = B.T @ Vxx @ A + 2 * Sux
            Qi = np.linalg.inv(Quu); K[k] = -Qi @ Qux; kf[k] = -Qi @ Qu
            Vx = Qx - Qux.T @ Qi @ Qu; Vxx = Qxx - Qux.T @ Qi @ Qux; Vxx = 0.5 * (Vxx + Vxx.T)
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            xn, dn, Jn = rollout(du, K, kf, xs, alpha, soft)
            if Jn < J: break
        else:
            mu *= 10
            if mu > 1e8: stop = True
            continue
        gain = (J - Jn) / J; xs, du, J = xn, dn, Jn; mu = max(mu / 5, 1e-6)
        if verbose: print(f"   iLQR (suavidad {soft}) {it}: coste {J:.0f} (mejora {100*gain:.1f} %)")
        if gain < 2e-3: stop = True
    return dict(x=xs, du=du, cost=J)


TVW = dict(acc=0.0, jerk=0.0, du=3.0e5, integ=1.0e4, qj=300.0, pos=1.0, radial=3.0, ang=0.05)     # ajustado en c3-c4 y f6-e4 con plantas perturbadas


def tvlqr_gains(kin, ref, P, sol, w=TVW):
    """Riccati hacia atras sobre el estado aumentado [dq, du1, du2, integral(dq)]. -> K (n,5,20)."""
    n, dt = ref.n, ref.dt; W = _weights(P["delay"]); M = NX + N
    S = None; K = np.empty((n, N, M)); mQ, mR = time_weights(ref, {**WEIGHTS, **w})
    Sxx, Sux, Suu = smooth_terms(w)[:3]; Qs = np.zeros((M, M)); Qs[:NX, :NX] = Sxx; Ns = np.zeros((N, M)); Ns[:, :NX] = Sux
    for k in range(n, -1, -1):
        j = min(max(k - 1, 0), n - 1); q = sol["x"][k][:5]
        Q = np.zeros((M, M))
        Q[:5, :5] = _task_cost(kin, ref, j, q, dict(pos=w["pos"] * mQ[j], radial=w["radial"], ang=w["ang"], q=w["qj"]))[2] / 2
        outer = own_integral(P).astype(float)                                # sin integrador NUESTRO en las juntas que ya integra el servo
        Q[NX:, NX:] = w["integ"] * 10 * np.diag(outer + 1e-9 * (1 - outer))
        if S is None: S = Q.copy(); continue
        _, A, B = dyn(P, W, sol["x"][k], sol["du"][k], ref.tau[k], dt, linear=True)
        Aa = np.eye(M); Aa[:NX, :NX] = A; Aa[NX:, :5] = dt * np.diag(own_integral(P) * 10.0); Ba = np.zeros((M, N)); Ba[:NX] = B
        R = w["du"] * mR[k] * np.eye(N) + Suu; G = Ba.T @ S @ Aa + Ns
        K[k] = np.linalg.solve(R + Ba.T @ S @ Ba, G)
        S = Q + Qs + Aa.T @ S @ Aa - G.T @ K[k]; S = 0.5 * (S + S.T)
    return K


TVKI = 3.0


# ------------------------------------------------------------------ politicas (misma interfaz en simulacion y robot)
class _Policy:
    def _limit(self, u, dt):
        lim = RATE * dt; u = self.u1 + np.clip(u - self.u1, -lim, lim)
        u = np.clip(u, self.kin.lo + 0.03, self.kin.hi - 0.03); u[4] = np.clip(u[4], -1.2, 1.2); return u

    def _idx(self, t): return int(np.clip(round(t / self.ref.dt), 0, self.ref.n - 1))


class Actual(_Policy):
    """el lazo de pick_place_real.run_ticks: resolved-rate con integracion sobre la orden + limite de velocidad."""
    def __init__(self, kin, ref, kp=None):
        self.kin, self.ref = kin, ref; self.c = ClosedLoopController(kin)
        if kp is not None: self.c.kp_p = kp; self.c.kp_o = 0.75 * kp

    def reset(self, q, u0): self.c.reset(u0); self.u1 = np.array(u0, float)

    def __call__(self, t, q, dt):
        k = self._idx(t); r = self.ref
        qc, _ = self.c.step(q, r.p[k], r.v[k], r.z[k], r.x[k], dt)
        self.u1 = self._limit(qc, dt); return self.u1.copy()


class Base(_Policy):
    """LINEA BASE barata: orden = q_ref adelantada - caida por gravedad + empuje contra la zona muerta + integral lenta."""
    def __init__(self, kin, ref, P, ki=5.0, kp=0.8, lead_s=0.08, db_frac=0.8):
        self.kin, self.ref, self.P, self.ki, self.kp, self.lead, self.dbf = kin, ref, P, ki, kp, lead_s, db_frac

    def reset(self, q, u0):
        self.u1 = np.array(u0, float); r = self.ref
        self.i = np.clip(self.u1 - SM.command_for(self.P, r.q[0], r.tau[0]), -0.06, 0.06)

    def __call__(self, t, q, dt):
        r, P = self.ref, self.P; k = self._idx(t); a = self._idx(t + self.lead)
        e = r.q[k] - q; vel = (r.q[a] - r.q[k]) / max(self.lead, dt)
        own = own_integral(P)
        self.i = np.clip(self.i + self.ki * e * dt * own, -0.08, 0.08)
        u = r.q[a] - np.where(own, P["c0"] + P["c1"] * r.tau[a], 0.0) + self.dbf * P["db"] * np.tanh(vel / 0.02) + self.kp * e + self.i
        self.u1 = self._limit(u, dt); return self.u1.copy()


class TVLQR(_Policy):
    """u(t) = u*(t) + [u(t-1) - u*(t-1)] + b' + du_fb,  du_fb = -K(t) (x - x*(t)).  Referencia, orden nominal y ganancias INTERPOLADAS en el tiempo
    (redondear a la muestra repetia o saltaba incrementos de la orden cuando el reloj tiembla: tirones)."""
    def __init__(self, kin, ref, sol, K, ki=0.0, P=None, antiwindup=True, kh=0.0, pre_s=0.0):
        self.kin, self.ref, self.sol, self.K, self.ki, self.P, self.aw = kin, ref, sol, K, ki, P, antiwindup
        self.kh = kh                                                         # CORRECCION EN PAUSAS: integral lento (1/s) del error articular respecto al objetivo, en agarre/suelta y pre_s antes
        m = np.array([l in HOLDS for l in ref.label]); pre = int(round(pre_s / ref.dt)); self.hold = m.copy()
        for k in np.nonzero(m[1:] & ~m[:-1])[0] + 1: self.hold[max(k - pre, 0):k] = True
        self.own = np.ones(N, bool) if P is None else own_integral(P)
        self.un = np.vstack([sol["x"][0][5:10], sol["x"][1:, 5:10]])            # un[i] = orden nominal vigente en el instante i*dt (un[0] = la inicial)

    def _at(self, t):
        """-> x*(t), u*(t), K(t)"""
        n = self.ref.n; f = min(max(t / self.ref.dt, 0.0), n - 1e-9); i = int(f); w = f - i
        x = (1 - w) * self.sol["x"][i] + w * self.sol["x"][i + 1]
        g = min(f + 1.0, float(n)); j = min(int(g), n - 1); wg = g - j; u = (1 - wg) * self.un[j] + wg * self.un[j + 1]
        K = (1 - w) * self.K[i] + w * self.K[min(i + 1, n - 1)]
        return x, u, K

    def reset(self, q, u0):
        self.u1 = np.array(u0, float); self.u2 = self.u1.copy(); self.z = np.zeros(N); x0 = self.sol["x"][0]
        self.b = np.clip((self.u1 - x0[5:10]) * self.own, -0.06, 0.06); self.b1 = self.b.copy(); self.b2 = self.b.copy()      # sesgo estimado de la orden (perturbacion constante)
        self.zs = x0[15:20].copy(); self.d1 = np.zeros(N); self.d2 = np.zeros(N); self.unp = x0[5:10].copy(); self.stall_t = 0.0; self.stalled = False; self.h = np.zeros(N); self.h1 = np.zeros(N); self.h2 = np.zeros(N)

    def __call__(self, t, q, dt):
        xs, un, K = self._at(t)
        eq = q - xs[:5]
        if self.aw:                                                          # anti-windup por BLOQUEO: mucho error sostenido -> ordenar la posicion medida
            self.stall_t = self.stall_t + dt if np.degrees(np.max(np.abs(eq))) > STALL_DEG else 0.0
            if self.stall_t > STALL_S: self.stalled = True
            if self.stalled:
                u = self._limit(q.copy(), dt); self.u2, self.u1 = self.u1, u; self.z[:] = 0; return u.copy()
        x = np.r_[q, self.u1, self.u2, self.zs, self.d1, self.d2, self.z]
        xd = np.r_[xs[:5], xs[5:10] + self.b1 + self.h1, xs[10:15] + self.b2 + self.h2, xs[15:20], xs[20:30], np.zeros(N)]
        b = np.clip(self.b - self.ki * np.clip(eq, -0.05, 0.05) * dt * self.own, -0.08, 0.08)
        k = self._idx(t)
        if self.kh > 0 and self.hold[k]: h = np.clip(self.h + self.kh * np.clip(self.ref.q[k] - q, -0.03, 0.03) * dt, -0.08, 0.08)
        else: h = self.h * np.exp(-dt / 0.8)                                 # al moverse se descarga suavemente
        want = self.u1 + (un - self.unp) + (b - self.b1) + (h - self.h1) - K @ (x - xd)
        u = self._limit(want, dt)
        free = (np.abs(want - u) < 1e-6) if self.aw else np.ones(N, bool)     # anti-windup por SATURACION
        self.z = np.clip(self.z + 10 * np.clip(eq, -0.05, 0.05) * dt * self.own * free, -0.5, 0.5)
        b = np.where(free, b, self.b); h = np.where(free, h, self.h)
        self.h2, self.h1, self.h = self.h1, h, h
        if self.P is not None:
            self.zs = np.clip(self.zs + self.P["ki"] * (self.u1 - q) * dt, -self.P["zmax"], self.P["zmax"])
        self.d2, self.d1 = self.d1, u - self.u1
        self.b2, self.b1, self.b = self.b1, b, b
        self.u2, self.u1, self.unp = self.u1, u, un
        return u.copy()


class Hibrido(_Policy):
    """TVLQR durante el movimiento; en la llegada (pre_s) y en las pausas de agarre/suelta, el lazo cartesiano integral de 'actual'.
    Transicion sin saltos: cada parte arranca de la ultima orden enviada. Anti-windup comun: junta lejos de lo previsto -> ordenar la posicion medida."""
    def __init__(self, kin, ref, tv, pre_s=0.4, kp=None):
        self.kin, self.ref, self.tv, self.act = kin, ref, tv, Actual(kin, ref, kp)
        m = np.array([l in HOLDS for l in ref.label]); pre = int(round(pre_s / ref.dt)); self.mask = m.copy()
        for k in np.nonzero(m[1:] & ~m[:-1])[0] + 1: self.mask[max(k - pre, 0):k] = True

    def reset(self, q, u0):
        self.tv.reset(q, u0); self.u1 = np.array(u0, float); self.inside = False; self.stall_t = 0.0; self.stalled = False

    def __call__(self, t, q, dt):
        k = self._idx(t); tv = self.tv
        self.stall_t = self.stall_t + dt if np.degrees(np.max(np.abs(q - tv.sol["x"][k][:5]))) > STALL_DEG else 0.0
        if self.stall_t > STALL_S: self.stalled = True
        if self.stalled:
            self.u1 = self._limit(q.copy(), dt); return self.u1.copy()
        if self.mask[k]:
            if not self.inside: self.act.reset(q, self.u1)
            u = self.act(t, q, dt)
            if tv.P is not None: tv.zs = np.clip(tv.zs + tv.P["ki"] * (tv.u1 - q) * dt, -tv.P["zmax"], tv.P["zmax"])
            tv.u2, tv.u1 = tv.u1, u.copy()
        else:
            if self.inside:                                                  # volver al TVLQR: la diferencia con su orden nominal queda como sesgo, no se corrige de golpe
                x, un, _k = tv._at(t - dt); tv.b = np.clip((tv.u1 - x[5:10]) * tv.own, -0.06, 0.06); tv.b1 = tv.b.copy(); tv.b2 = tv.b.copy(); tv.z[:] = 0; tv.u2 = tv.u1.copy(); tv.unp = un; tv.d1[:] = 0; tv.d2[:] = 0
            u = tv(t, q, dt); self.stalled = self.stalled or tv.stalled
        self.inside = bool(self.mask[k]); self.u1 = u.copy(); return u


class Suave(_Policy):
    """MOVIMIENTO FINO: orden = trayectoria articular de referencia (lisa) + una correccion LENTA (caida del modelo + integral), sin termino proporcional ni salto de zona muerta,
    asi el ruido y los atascos del encoder no se trasladan a la orden. En las pausas el integral actua mas deprisa para asentar. Anti-windup: recorte, congelado si la orden satura y paro si se bloquea."""
    def __init__(self, kin, ref, P, ki=1.2, ki_pausa=3.0, lead_s=0.08):
        self.kin, self.ref, self.P, self.ki, self.kip, self.lead = kin, ref, P, ki, ki_pausa, lead_s

    def reset(self, q, u0):
        r = self.ref; self.u1 = np.array(u0, float); self.off = self.u1 - r.q[0]; self.drop = self.P["c0"] + self.P["c1"] * r.tau[0]
        self.i = np.clip(self.off + self.drop, -0.08, 0.08); self.stall_t = 0.0; self.stalled = False

    def _q(self, t):
        """referencia articular INTERPOLADA en el tiempo (redondear a la muestra repite y salta muestras cuando el reloj tiembla: orden a tirones)."""
        r = self.ref; x = min(max(t / r.dt, 0.0), r.n - 1.0); i = int(x); f = x - i
        return (1 - f) * r.q[i] + f * r.q[min(i + 1, r.n - 1)]

    def __call__(self, t, q, dt):
        r = self.ref; k = self._idx(t); qa = self._q(t + self.lead); qk = self._q(t); e = qk - q
        self.stall_t = self.stall_t + dt if np.degrees(np.max(np.abs(e))) > 2 * STALL_DEG else 0.0
        if self.stall_t > STALL_S: self.stalled = True
        if self.stalled:
            self.u1 = self._limit(q.copy(), dt); return self.u1.copy()
        pausa = r.label[k] in HOLDS; ki = self.kip if pausa else self.ki
        i_new = np.clip(self.i + ki * np.clip(e, -0.03, 0.03) * dt, -0.08, 0.08)
        want = (qk if pausa else qa) - (self.P["c0"] + self.P["c1"] * r.tau[self._idx(t + self.lead)]) + i_new
        u = self._limit(want, dt); self.i = np.where(np.abs(want - u) < 1e-6, i_new, self.i); self.u1 = u; return u.copy()


def model_info(path):
    """metadatos del modelo: {'p': {junta: P con la que se identifico, solo las distintas de 16}, 'ajuste': {controlador: parametros ajustados}}"""
    j = json.loads(Path(path).read_text()); return j.get("p", {}), j.get("ajuste", {})


def make(kin, ref, P, name, cache=None, **kw):
    if name == "actual": return Actual(kin, ref, **kw)
    if name == "base": return Base(kin, ref, P, **kw)
    if name == "suave": return Suave(kin, ref, P, **kw)
    if name == "hibrido":
        tvkw = kw.pop("tvlqr", {}); return Hibrido(kin, ref, make(kin, ref, P, "tvlqr", **dict(tvkw)), **kw)
    if name == "tvlqr":
        ki = kw.pop("ki", TVKI); kh = kw.pop("kh", 0.0); pre = kw.pop("pre_s", 0.0); w_il = {**WEIGHTS, **kw.pop("ilqr", {})}; w_k = {**TVW, **kw}
        def solve():
            sol = optimize(kin, ref, P, w_il); return dict(x=sol["x"], du=sol["du"], K=tvlqr_gains(kin, ref, P, sol, w_k))
        d = _cached("tvlqr", _key(ref.p, ref.v, ref.z, ref.q, ref.q0, ref.dt, list(ref.label), P, w_il, w_k), solve)
        return TVLQR(kin, ref, dict(x=d["x"], du=d["du"]), d["K"], ki, P, True, kh, pre)
    raise ValueError(name)


# ------------------------------------------------------------------ simulacion y metricas
def simulate(kin, ref, pol, plant_params, rng, dt_jitter=0.002):
    u0 = SM.command_for(plant_params, ref.q[0], ref.tau[0])
    plant = SM.Plant(kin, plant_params, ref.q[0], u0)
    pol.reset(plant.read(), u0); t = 0.0; T, Q, U = [], [], []
    while t < ref.n * ref.dt - 1e-9:
        dt = ref.dt + rng.uniform(-dt_jitter, dt_jitter) if dt_jitter else ref.dt
        q = plant.read(); u = pol(t, q, dt); plant.write(u, dt)
        T.append(t); Q.append(plant.q.copy()); U.append(u); t += dt
    return np.array(T) , np.array(Q), np.array(U)


def metrics(kin, ref, T, Q):
    idx = np.clip(np.round(T / ref.dt).astype(int), 0, ref.n - 1)
    p = np.array([kin.fk(q)[0] for q in Q]); err = 1000 * (p - ref.p[idx]); en = np.linalg.norm(err, axis=1)
    lab = [ref.label[i] for i in idx]
    m = dict(rms=float(np.sqrt(np.mean(en ** 2))), p95=float(np.percentile(en, 95)))
    lift = [i for i, l in enumerate(lab) if l.startswith("ascenso")]
    if lift:
        a = lift[0]; p0 = p[max(a - 1, 0)]; ps = ref.p[idx[a]]
        rad = ps[:2] / np.linalg.norm(ps[:2]); low = [i for i in lift if 1000 * (p[i, 2] - p0[2]) <= 24]
        d = 1000 * (p[low][:, :2] - p0[:2]) @ rad
        m["despegue_radial"] = float(np.max(np.abs(d))) if len(d) else np.nan
    for key, name in (("cerrar", "err_agarre"), ("soltar", "err_suelta")):
        e = [i for i, l in enumerate(lab) if l == key]
        if e: m[name] = float(en[e[-1]])
    return m


# ------------------------------------------------------------------ tarea de prueba: la jugada (sin aproximacion articular)
def task(kin, cfg, board, src, dst, speed=0.4, tspeed=0.32):
    from tasks import plan_pick_place
    xy = lambda s: board.square_center(s)[:2]
    q0 = kin.q_ref.copy()
    S, info = plan_pick_place(kin, board, cfg, xy(src), xy(dst), 0.039, kin.fk(q0)[0], (0, 0, -1), q0=q0, extra_h=0.028, separate_tilts=True,
                              via_radius=0.17, closing_mode="tangential", z_grasp=0.0263, vertical_hover=True, place_dz=0.0, preload=0.003)
    keep = [s for s in S if not isinstance(s, JointSegment)]
    segs = [(s, tspeed if s.label == "transporte" else speed) for s in keep]
    s0 = keep[0]; x0 = s0.x_des[0] if isinstance(s0.x_des, tuple) else s0.x_des
    q_start, inf = kin.ik_multi(s0.p0, s0.z0, x0, q0=q0, margin=0.02)
    if not inf["ok"]: raise RuntimeError(f"sin IK al inicio de {src}->{dst}")
    return Reference(kin, segs, q_start)


def task_vertical(kin, cfg, board, sq, z_low=0.045, z_high=0.085, speed=0.4):
    """referencia JUSTA para comparar controladores: bajar y subir dos veces en vertical sobre una casilla, alto sobre el tablero (sin transporte)."""
    c = board.square_center(sq)[:2]; u = c / np.linalg.norm(c); hi, lo = np.r_[c, z_high], np.r_[c, z_low]
    z = np.r_[u * np.sin(np.radians(12)), -np.cos(np.radians(12))]; x = np.array([-u[1], u[0], 0.0]); x = x if x[0] >= 0 else -x
    T_ = (z_high - z_low) / 0.05; S = []
    for a, b, lab, dur in ((hi, lo, "descenso", T_), (lo, lo, "cerrar", 0.8), (lo, hi, "ascenso con pieza", T_),
                           (hi, lo, "descenso destino", T_), (lo, lo, "soltar", 0.8), (lo, hi, "retirada", T_)):
        S.append((Segment(a, b, z, z, x, dur, label=lab), speed))
    q_start, inf = kin.ik_multi(hi, z, x, q0=kin.q_ref, margin=0.02)
    if not inf["ok"]: raise RuntimeError(f"sin IK sobre {sq} a {z_high*1000:.0f} mm")
    return Reference(kin, S, q_start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jugadas", nargs="*", default=["d3-d5", "d5-d3", "b4-c6", "g6-f4"])
    ap.add_argument("--modelo", default=str(SM.MODEL_JSON), help="modelo de servo (json de sysid.py)")
    ap.add_argument("--plantas", type=int, default=20); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--escala", type=float, default=1.0)
    a = ap.parse_args()
    cfg = load_config(); kin = SO101Kin(cfg=cfg); board = Board(cfg, cfg["real_robot"].get("plays", "white")); P = SM.load(a.modelo); SM.MODEL_JSON = Path(a.modelo); tuned = model_info(a.modelo)[1]
    names = [("actual", {}), ("base", {}), ("tvlqr", {})] + [(n + "_ajust", dict(tuned[n])) for n in ("base", "tvlqr") if n in tuned]
    print(f"escala de perturbacion {a.escala} | modelo {SM.MODEL_JSON.name}")
    res = {n: [] for n, _ in names}; nom = {n: [] for n, _ in names}
    for mv in a.jugadas:
        src, dst = mv.split("-")
        try: ref = task_vertical(kin, cfg, board, src) if src == dst else task(kin, cfg, board, src, dst)
        except RuntimeError as e: print(f"{mv}: omitida ({e})"); continue
        pols = {n: make(kin, ref, P, n.split("_")[0], **dict(kw)) for n, kw in names}
        print(f"{mv}: {ref.n} muestras ({ref.n*ref.dt:.1f} s)", flush=True)
        rng = np.random.default_rng(a.seed)
        plants = [SM.perturb(P, rng, a.escala) for _ in range(a.plantas)]
        for n, _ in names:
            T, Q, _u = simulate(kin, ref, pols[n], P, np.random.default_rng(0), 0.0); nom[n].append(metrics(kin, ref, T, Q))
            for i, pl in enumerate(plants):
                T, Q, _u = simulate(kin, ref, pols[n], pl, np.random.default_rng(100 + i)); res[n].append(metrics(kin, ref, T, Q))
    keys = ["rms", "p95", "despegue_radial", "err_agarre", "err_suelta"]
    for title, D in (("PLANTA NOMINAL (igual al modelo de diseno: optimista)", nom), ("PLANTAS PERTURBADAS (mediana / percentil 90)", res)):
        print(f"\n{title}   [mm]")
        print(f"{'':12s}" + "".join(f"{k:>18s}" for k in keys))
        for n, _ in names:
            cells = []
            for k in keys:
                v = np.array([m[k] for m in D[n] if k in m])
                cells.append(f"{np.median(v):.2f} / {np.percentile(v, 90):.2f}" if D is res else f"{np.mean(v):.2f}")
            print(f"{n:12s}" + "".join(f"{c:>18s}" for c in cells))


if __name__ == "__main__":
    main()
