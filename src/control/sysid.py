"""IDENTIFICACION del modelo de servo (control/servo_model.py) con los registros de ciclo. Solo lee CSV: NO toca el robot.

  ./py.sh control/sysid.py [--ticks control/reports/phase2/pick_place_ticks.csv ...] [--no_guardar]

Ajusta por ERROR DE SIMULACION (ventanas de 2 s en lazo abierto alimentadas con la orden registrada), Levenberg-Marquardt con jacobiano numerico.
Entrena con las ventanas antiguas y valida con las mas recientes (--test, fraccion). Solo etapas con los servos a 400 pasos/s y aceleracion 20
(las etapas rapidas usan otros registros)."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin
import servo_model as SM

HERE = Path(__file__).resolve().parent
JOINTS = ["pan", "lift", "elbow", "wflex", "roll"]
PRECISE = ("descenso", "descenso destino", "ascenso con pieza", "retirada", "cerrar", "soltar", "excitacion", "prueba")
#               a     db      c0      c1     vmax   amax  delay  ki    zmax
LO = np.array([1.0, 0.0, -0.15, -0.40, 0.30, 0.8, 0.0, 0.0, 0.0])
HI = np.array([25., 0.06, 0.15, 0.40, 0.75, 12.0, 4.0, 25., 0.12])
X0 = np.array([6.0, 0.006, 0.0, 0.0, 0.60, 3.0, 0.5, 0.0, 0.0])
X0_I = np.array([10.0, 0.008, 0.0, 0.0, 0.60, 3.0, 0.8, 2.0, 0.05])      # arranque para juntas con integrador
NZ = 150                            # ciclos previos usados para estimar el estado del integrador al inicio de cada ventana
CEIL_V, CEIL_A = 0.61, 3.07          # registros 46=400 pasos/s y 41=20


def read_runs(paths):
    """tramos contiguos -> lista de dict(t, label, q(N,5), u(N,5))."""
    runs = []
    for p in paths:
        cur = []
        for r in csv.reader(open(p)):
            if len(r) != 18: continue
            try: row = (float(r[0]), r[1], np.array(r[3:8], float), np.array(r[13:18], float))
            except ValueError: continue
            if cur and (row[0] - cur[-1][0] > 0.2 or row[0] <= cur[-1][0]): runs.append(cur); cur = []
            cur.append(row)
        if cur: runs.append(cur)
    return [dict(t=np.array([r[0] for r in x]), label=[r[1] for r in x], q=np.array([r[2] for r in x]), u=np.array([r[3] for r in x])) for x in runs]


def windows(runs, L=60, stride=40, pre=5):
    """ventanas de L ciclos (+pre de historia de orden) solo en etapas precisas y con movimiento."""
    W = []
    for r in runs:
        N = len(r["t"])
        for s in range(0, N - L - pre - 1, stride):
            sl = slice(s, s + L + pre + 1)
            if any(l not in PRECISE for l in r["label"][sl]): continue
            if np.max(np.ptp(r["u"][sl], axis=0)) < np.radians(0.5): continue
            i0 = max(s + pre - NZ, 0); i1 = s + pre; pad = NZ - (i1 - i0)                      # historia para el integrador (rellena con dt=0 si no hay)
            hist = lambda x: np.concatenate([np.repeat(x[i0:i0 + 1], pad, 0), x[i0:i1]])
            W.append(dict(t0=r["t"][s], exc="excitacion" in r["label"][sl], u=r["u"][sl], q=r["q"][sl], dt=np.diff(r["t"][sl]),
                          zu=hist(r["u"]), zq=hist(r["q"]), zdt=np.concatenate([np.zeros(pad), np.diff(r["t"][i0:i1 + 1])])))
    return W


def pack(kin, W, pre=5):
    U = np.stack([w["u"] for w in W], 1); Q = np.stack([w["q"] for w in W], 1)          # (T, nW, 5)
    DT = np.stack([w["dt"] for w in W], 1)                                              # (T-1, nW)
    tau = SM.gravity_torque(kin, Q.reshape(-1, 5)).reshape(Q.shape)                     # par en la pose MEDIDA (varia despacio)
    Zu = np.stack([w["zu"] for w in W], 1); Zq = np.stack([w["zq"] for w in W], 1); Zdt = np.clip(np.stack([w["zdt"] for w in W], 1), 0, 0.2)
    tau0 = SM.gravity_torque(kin, Zq[0])
    return U, Q, DT, tau, pre, (Zu, Zq, Zdt, tau0)


def rollout(theta, j, data):
    """theta (9,) o (9,K): simula la junta j en todas las ventanas -> (T-pre-1, nW, K)."""
    U, Q, DT, tau, pre, (Zu, Zq, Zdt, tau0) = data
    th = theta.reshape(len(SM.NAMES), -1); P = {n: th[i][None, :] for i, n in enumerate(SM.NAMES)}
    T, nW = Q.shape[:2]; K = th.shape[1]
    q = np.repeat(Q[pre, :, j][:, None], K, 1)
    v = np.repeat(((Q[pre, :, j] - Q[pre - 1, :, j]) / DT[pre - 1])[:, None], K, 1)
    out = np.empty((T - pre - 1, nW, K))
    n = np.floor(th[6]).astype(int); f = th[6] - n
    z = SM.steady_z(P, tau0[:, j][:, None]) * np.ones((nW, K))
    if np.any(th[7] > 0):                                   # integrador: se propaga con la orden y la medida REALES antes de la ventana
        for k in range(len(Zdt)):
            z = np.clip(z + P["ki"] * (Zu[k, :, j] - Zq[k, :, j])[:, None] * Zdt[k][:, None], -P["zmax"], P["zmax"])
    for k in range(pre, T - 1):
        ue = (1 - f)[None, :] * U[k - n, :, j].T + f[None, :] * U[np.maximum(k - n - 1, 0), :, j].T
        q, v, z = SM.step(P, q, v, ue, tau[k, :, j][:, None], DT[k][:, None], z)
        out[k - pre] = q
    return out


def residual(theta, j, data):
    out = rollout(theta, j, data)
    ref = data[1][data[4] + 1:, :, j][:, :, None]
    r = out - ref
    s = np.radians(0.5)
    r = r / np.sqrt(1 + (r / s) ** 2 / 4)                       # perdida robusta (paradas del bus, contactos)
    return r.reshape(-1, r.shape[2])


def fit(j, data, iters=40, integrador=False):
    th = (X0_I if integrador else X0).copy(); r = residual(th, j, data)[:, 0]; cost = r @ r; lam = 1e-2
    step_h = np.array([0.15, 0.0008, 0.0015, 0.002, 0.01, 0.15, 0.1, 0.1, 0.002])
    free = np.arange(9 if integrador else 7); N_ = len(free)
    for _ in range(iters):
        hs = np.where(th + step_h > HI, -step_h, step_h)
        R = residual(np.column_stack([th] + [th + np.eye(9)[i] * hs[i] for i in free]), j, data)
        r = R[:, 0]; J = (R[:, 1:] - r[:, None]) / hs[free][None, :]
        H, g = J.T @ J, J.T @ r; ok = False
        for _t in range(8):
            d = np.zeros(9); d[free] = -np.linalg.solve(H + lam * (np.diag(np.diag(H)) + 1e-6 * np.eye(N_)), g)
            new = np.clip(th + d, LO, HI); rn = residual(new, j, data)[:, 0]; cn = rn @ rn
            if cn < cost: ok = True; break
            lam *= 6
        if not ok: break
        done = (cost - cn) < 1e-5 * cost
        th, cost, lam = new, cn, max(lam / 4, 1e-5)
        if done: break
    return th


def rms_deg(theta, j, data):
    e = rollout(theta, j, data)[:, :, 0] - data[1][data[4] + 1:, :, j]
    return float(np.degrees(np.sqrt(np.mean(e ** 2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", nargs="*", default=[str(HERE / "reports/phase2/pick_place_ticks.csv")])
    ap.add_argument("--test", type=float, default=0.25); ap.add_argument("--max_windows", type=int, default=700)
    ap.add_argument("--no_guardar", action="store_true")
    ap.add_argument("--juntas", nargs="+", choices=JOINTS, default=JOINTS, help="juntas a ajustar; las demas se copian de --base")
    ap.add_argument("--base", default=str(SM.MODEL_JSON), help="modelo del que se copian las juntas no ajustadas")
    ap.add_argument("--salida", default=str(SM.MODEL_JSON))
    ap.add_argument("--validar", nargs="*", default=None, help="registros reservados SOLO para validar (si se dan, todo --ticks es entrenamiento)")
    ap.add_argument("--integrador", nargs="*", choices=JOINTS, default=[], help="juntas con I > 0: se ajusta tambien ki y zmax")
    a = ap.parse_args()
    kin = SO101Kin()
    W = sorted(windows(read_runs(a.ticks)), key=lambda w: w["t0"])
    if a.validar:
        Wtr, Wte = W[-a.max_windows * 2:], windows(read_runs(a.validar))
        print(f"ventanas: entrenamiento {len(Wtr)} | validacion {len(Wte)} (registros reservados)")
    else:
        exc = [w for w in W if w["exc"]]; W2 = [w for w in W if not w["exc"]]          # la excitacion va SIEMPRE a entrenamiento (recorre una junta tras otra)
        if not W2: raise SystemExit("hacen falta registros de jugadas ademas de la excitacion (para validar): pasa los dos con --ticks, o usa --validar")
        n_te = max(1, int(len(W2) * a.test)); Wte = W2[-n_te:]; Wtr = W2[:-n_te][-a.max_windows:] + exc
        print(f"ventanas: {len(W)} total | entrenamiento {len(Wtr)} ({len(exc)} de excitacion) | validacion {len(Wte)} (jugadas mas recientes)")
    tr, te = pack(kin, Wtr), pack(kin, Wte)
    params = {n: [] for n in SM.NAMES}; rep = {}
    naive = np.array([5.0, 0, 0, 0, CEIL_V, CEIL_A, 0.0, 0.0, 0.0])          # comparacion: primer orden sin zona muerta ni caida
    print(f"\n{'junta':6s} {'a(1/s)':>7s} {'db(deg)':>8s} {'c0(deg)':>8s} {'c1(deg/Nm)':>10s} {'vmax':>6s} {'amax':>6s} {'ret':>5s} | RMS validacion (deg): primer orden -> modelo   [orden=posicion]")
    for j, n in enumerate(JOINTS):
        if n not in a.juntas:
            b = json.loads(Path(a.base).read_text())
            for k in SM.NAMES: params[k].append(b["params"].get(k, [0.0] * 5)[j])
            rep[n] = dict(copiada_de=a.base); print(f"{n:6s} (copiada de {Path(a.base).name})"); continue
        th = fit(j, tr, integrador=n in a.integrador)
        if n in a.integrador:
            alt = fit(j, tr); 
            print(f"       ({n}: sin integrador en el modelo, RMS validacion {rms_deg(alt, j, te):.3f}) ki {th[7]:.2f} 1/s, zmax {np.degrees(th[8]):.2f} deg")
        e_id = float(np.degrees(np.sqrt(np.mean((te[0][te[4]:-1, :, j] - te[1][te[4] + 1:, :, j]) ** 2))))
        r0, r1 = rms_deg(naive, j, te), rms_deg(th, j, te)
        print(f"{n:6s} {th[0]:7.2f} {np.degrees(th[1]):8.3f} {np.degrees(th[2]):8.3f} {np.degrees(th[3]):10.2f} {th[4]:6.2f} {th[5]:6.2f} {th[6]:5.2f} |      {r0:6.3f} -> {r1:6.3f}   [{e_id:.3f}]")
        for i, k in enumerate(SM.NAMES): params[k].append(float(th[i]))
        rep[n] = dict(rms_val_deg=r1, rms_primer_orden_deg=r0, rms_identidad_deg=e_id, rms_entrenamiento_deg=rms_deg(th, j, tr), en_limite=[SM.NAMES[i] for i in range(9 if n in a.integrador else 7) if np.isclose(th[i], LO[i]) or np.isclose(th[i], HI[i])])
        if rep[n]["en_limite"]: print(f"       (parametros en el limite de busqueda: {rep[n]['en_limite']})")
    if not a.no_guardar:
        out = Path(a.salida); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(params=params, informe=rep, ventanas=[len(Wtr), len(Wte)]), indent=1))
        print("\nguardado:", out)


if __name__ == "__main__":
    main()
