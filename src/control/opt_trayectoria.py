"""OPTIMIZACION DE TRAYECTORIA (referencia cartesiana) para que la siga el controlador actual. Transcripcion directa a 30 Hz:

  variables  p_k (posicion del TCP en cada instante)
  minimizar  sum |jerk_k|^2 + w_acc |acel_k|^2  (+ preferencia suave por pasar a mitad de camino por un radio comodo)
  sujeto a   reposo en los dos agarres (posicion exacta, velocidad y aceleracion nulas)
             PASILLO VERTICAL: durante la subida y la bajada (primeros/ultimos instantes) x,y fijos sobre la casilla
             altura minima entre los dos pasillos (z >= hover) y maxima
             velocidad articular <= qd_max (se alarga la duracion hasta cumplirlo)
El problema es un QP separable por eje; las desigualdades en z se resuelven por conjunto activo. No usa ningun modelo de los servos."""
from __future__ import annotations
import numpy as np
from controller import min_jerk


class SampledSegment:
    """tramo dado por muestras a dt: misma interfaz que controller.Segment (sample -> p, v, z, x; p0, p1, z0, z1, x_des, gripper). Interpolado en el tiempo."""
    sampled = True

    def __init__(self, P, Z, X, dt, label):
        self.P, self.Z, self.X, self.dt, self.label = np.array(P, float), Z, X, dt, label; self.gripper = None
        self.V = np.gradient(self.P, dt, axis=0); self.T = len(self.P) * dt

    def sample(self, t):
        f = float(np.clip(t / self.dt - 1.0, 0.0, len(self.P) - 1.0)); i = int(f); w = f - i; j = min(i + 1, len(self.P) - 1)
        m = lambda A: (1 - w) * A[i] + w * A[j]
        z, x = m(self.Z), m(self.X); return m(self.P), m(self.V), z / np.linalg.norm(z), x / np.linalg.norm(x)

    z0 = property(lambda s: s.Z[0]); z1 = property(lambda s: s.Z[-1]); x_des = property(lambda s: (s.X[0], s.X[-1]))
    p0 = property(lambda s: s.P[0])

    @property
    def p1(self): return self.P[-1]

    @p1.setter
    def p1(self, new):
        """mover el punto final (alineacion de la pieza en el destino): el desplazamiento se reparte suavemente a lo largo del tramo."""
        d = np.asarray(new, float) - self.P[-1]; s = np.array([min_jerk(k / (len(self.P) - 1))[0] for k in range(len(self.P))])
        self.P = self.P + s[:, None] * d; self.V = np.gradient(self.P, self.dt, axis=0)


def optimizar_plan(kin, S, q_seed, t_factor=0.85, qd_max=0.45):
    """En un plan de tasks.plan_pick_place con precarga y hover vertical: sustituye [2o ascenso con pieza, transporte, descenso destino] por UN trayecto optimizado.
    El despegue lento (primer 'ascenso con pieza') se conserva: es lo que evita arrastrar a las vecinas."""
    L = [s.label for s in S]; a = [i for i, l in enumerate(L) if l == "ascenso con pieza"]; it, idd = L.index("transporte"), L.index("descenso destino")
    if len(a) != 2: raise RuntimeError("la trayectoria optimizada requiere el modo --vecinos (--vertical y --precarga_mm > 0)")
    up2, tr, down = S[a[1]], S[it], S[idd]
    class _D: pass
    d0 = _D(); d0.p0, d0.p1, d0.z1, d0.x_des = up2.p1, up2.p0, up2.z1, up2.x_des if not isinstance(up2.x_des, tuple) else up2.x_des[0]
    d1 = _D(); d1.p0, d1.p1, d1.z1, d1.x_des = down.p0, down.p1, down.z1, down.x_des if not isinstance(down.x_des, tuple) else down.x_des[1]
    L_arc = tr.length() if hasattr(tr, "length") else float(np.linalg.norm(tr.p1 - tr.p0))
    T0 = up2.T / 0.4 + max(1.0, L_arc / 0.12) / 0.32 + down.T / 0.4
    hz = float(min(up2.p1[2], down.p0[2])); ss = None
    # ELEVACION EXTRA en la parte central (para librar piezas en trayectos largos): se prueba de mas alto a mas bajo, con y sin inclinar mas la pinza, y se toma lo primero alcanzable
    largo = float(np.linalg.norm(np.asarray(d1.p0[:2]) - np.asarray(d0.p0[:2])))
    cand = [(z, b) for z in (0.120, 0.112, 0.104, 0.096, 0.088, 0.080, 0.072) if z > hz + 0.006 and largo > 0.045 for b in (0.0, 12.0)]
    for zm, bump in cand + [(None, 0.0)]:
        try: ss, info = optimized_leg(kin, d0, d1, q_seed, t_factor * T0, qd_max=qd_max, hover=hz, z_mid=zm, bump_deg=bump); info.update(z_mid=zm, bump=bump); break
        except (RuntimeError, np.linalg.LinAlgError):
            if zm is None: raise
    seg = SampledSegment(np.vstack([s.P for s in ss]), np.vstack([s.Z for s in ss]), np.vstack([s.X for s in ss]), ss[0].dt, "descenso destino")
    return S[:a[1]] + [seg] + S[idd + 1:], info


def _qp(H, g, Aeq, beq, lb=None, ub=None):
    """min 1/2 p'Hp - g'p  s.a. Aeq p = beq, lb <= p <= ub (conjunto activo simple)."""
    n = len(g); active = {}
    for _ in range(200):
        A = np.vstack([Aeq] + [np.eye(n)[i:i + 1] for i in active]) if active else Aeq
        b = np.r_[beq, [active[i] for i in active]]
        m = len(b); K = np.block([[H, A.T], [A, np.zeros((m, m))]]); sol = np.linalg.solve(K + np.diag(np.r_[np.zeros(n), -1e-12 * np.ones(m)]), np.r_[g, b])
        p, lam = sol[:n], sol[n + len(beq):]
        new = False
        for bound, sign in ((lb, -1), (ub, 1)):
            if bound is None: continue
            viol = sign * (p - bound)
            viol[list(active)] = 0
            if viol.max() > 1e-5: i = int(np.argmax(viol)); active[i] = bound[i]; new = True
        if new: continue
        drop = None                                                          # soltar una restriccion activa cuyo multiplicador tiene el signo equivocado
        for (i, val), l in zip(list(active.items()), lam):
            s = -1 if (lb is not None and val == lb[i]) else 1
            if s * l < -1e-9: drop = i; break
        if drop is None: return p
        del active[drop]
    return p


def leg(g0, g1, z_hover, T, T_vert, dt=1.0 / 30, w_acc=0.15, via_r=0.17, w_via=2.0e3, z_max=None, z_mid=None):
    """trayecto entre dos agarres g0 -> g1 (m). -> P (N,3) a dt, indices de fin de subida y comienzo de bajada."""
    N = int(np.ceil(T / dt)); nv = int(round(T_vert / dt)); n = N + 1
    D2 = np.diff(np.eye(n), 2, axis=0) / dt ** 2; D3 = np.diff(np.eye(n), 3, axis=0) / dt ** 3
    H = dt * (D3.T @ D3 + w_acc * 100 * D2.T @ D2); H = 0.5 * (H + H.T) / 1e3
    mid = n // 2; am = np.arctan2(g0[1], g0[0]) + ((np.arctan2(g1[1], g1[0]) - np.arctan2(g0[1], g0[0]) + np.pi) % (2 * np.pi) - np.pi) / 2
    rm = max(via_r, 0.5 * (np.hypot(*g0[:2]) + np.hypot(*g1[:2]))); via = np.array([rm * np.cos(am), rm * np.sin(am)])
    E = np.eye(n); P = np.zeros((n, 3))
    for ax in range(3):
        rows = [E[0], E[1], E[2], E[-1], E[-2], E[-3]]; rhs = [g0[ax]] * 3 + [g1[ax]] * 3; Ha = H.copy(); g = np.zeros(n); lb = ub = None
        if ax < 2:
            rows += [E[k] for k in range(3, nv + 1)] + [E[n - 1 - k] for k in range(3, nv + 1)]
            rhs += [g0[ax]] * (nv - 2) + [g1[ax]] * (nv - 2)
            Ha[mid, mid] += w_via / 1e3 * dt * 30; g[mid] += w_via / 1e3 * dt * 30 * via[ax]
        else:
            lb = np.full(n, min(g0[2], g1[2]) - 1e-4); lb[nv:n - nv] = z_hover - 0.004; ub = np.full(n, (z_max or z_hover + 0.006))
            if z_mid is not None:                                              # meseta alta en la mitad central del tramo entre pasillos
                m = n - 2 * nv; i0_, i1_ = nv + int(0.25 * m), n - nv - int(0.25 * m); ub[nv:n - nv] = z_mid + 0.006; lb[i0_:i1_] = z_mid - 0.002
        P[:, ax] = _qp(Ha, g, np.array(rows), np.array(rhs), lb, ub)
    return P[1:], nv, N - nv


def tool_axes(z0, x0, z1, x1, N, a, b):
    """orientacion: fija en los pasillos verticales, girando suavemente (min-jerk) entre ellos."""
    s = np.array([min_jerk((k - a) / max(b - a, 1))[0] for k in range(N)])
    Z = (1 - s)[:, None] * z0 + s[:, None] * z1; Z /= np.linalg.norm(Z, axis=1)[:, None]
    X = (1 - s)[:, None] * x0 + s[:, None] * x1; X /= np.linalg.norm(X, axis=1)[:, None]
    return Z, X


def optimized_leg(kin, down0, down1, q_seed, T0, dt=1.0 / 30, qd_max=0.40, T_vert=2.0, hover=None, z_mid=None, bump_deg=0.0):
    """leg() + orientacion + comprobacion articular; alarga T hasta cumplir qd_max. -> lista de SampledSegment (ascenso, transporte, descenso) e info."""
    g0, g1 = down0.p1, down1.p1; zh = min(down0.p0[2], down1.p0[2]) if hover is None else hover; x0 = np.asarray(down0.x_des, float); x1 = np.asarray(down1.x_des, float)
    T = T0; Tv = T_vert
    for it in range(14):
        P, a, b = leg(g0, g1, zh, T, Tv, dt, z_mid=z_mid); N = len(P); Z, X = tool_axes(down0.z1, x0, down1.z1, x1, N, a, b)
        if bump_deg:                                                           # inclinar mas hacia fuera en la mitad (mas altura alcanzable cerca de la base)
            env = np.sin(np.pi * np.clip((np.arange(N) - a) / max(b - a, 1), 0, 1)) ** 2
            u = P[:, :2] / np.linalg.norm(P[:, :2], axis=1)[:, None]; ang = np.radians(bump_deg) * env
            Z = Z + np.c_[u * ang[:, None], np.zeros(N)]; Z /= np.linalg.norm(Z, axis=1)[:, None]
        q = np.array(q_seed, float); Q = []; K = list(range(0, N, 3))
        for k in K:
            q, inf = kin.ik(P[k], Z[k], X[k], q0=q, max_iters=60, margin=0.02)
            tol_ = 0.003 if (k <= a + 2 or k >= b - 2) else 0.007             # en el aire (parte central) no hace falta precision de 3 mm; en las subidas y bajadas se mantiene
            if inf["pos_err_m"] > tol_: raise RuntimeError(f"trayectoria optimizada sin IK (muestra {k}, {inf['pos_err_m']*1000:.1f} mm, {'pasillo' if tol_ < 0.005 else 'centro'}, N={N}, a={a}, b={b})")
            Q.append(q.copy())
        v = np.max(np.abs(np.diff(Q, axis=0)), axis=1) / (3 * dt); mid_k = np.array(K[1:]); en_pasillo = (mid_k <= a + 2) | (mid_k >= b - 2)
        qd_v = float(v[en_pasillo].max()); qd_m = float(v[~en_pasillo].max()); qd = max(qd_v, qd_m)
        if qd <= qd_max: break
        if qd_v > qd_max: f = min(1.2, max(1.05, qd_v / qd_max)); Tv *= f; T += 2 * Tv * (1 - 1 / f)       # alarga solo los pasillos
        if qd_m > qd_max: T += max(0.4, (T - 2 * Tv) * (qd_m / qd_max - 1))                                 # alarga solo el tramo central
    segs = [SampledSegment(P[:a], Z[:a], X[:a], dt, "ascenso"), SampledSegment(P[a:b], Z[a:b], X[a:b], dt, "transporte"), SampledSegment(P[b:], Z[b:], X[b:], dt, "descenso")]
    return segs, dict(T=T, Tv=Tv, qd=qd, r_min=float(np.min(np.hypot(P[:, 0], P[:, 1]))), z_min_medio=float(P[a:b, 2].min()))
