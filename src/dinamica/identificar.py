#!/usr/bin/env python3
"""IDENTIFICACION DE LA DINAMICA COMPLETA con las trayectorias de excitacion. NO toca el robot.   /usr/bin/python3 src/dinamica/identificar.py

  (M(q) + J) qdd + C(q,qd) qd + g(q) + B qd + (F + G|g(q)|) tanh(qd/e) + o  =  (u(t - Td) - q) / a
   M, C, g: cuerpo rigido (Pinocchio)   |   J, B, F, G, o, a, Td: por junta, identificados

Metodo de error de salida: se eligen los parametros (todos fisicamente posibles) que hacen que la SIMULACION reproduzca el movimiento real.
Ajusta con lento + medio + rapido; VALIDA simulando la trayectoria 'validacion' (no usada) solo a partir de las ordenes."""
import json
import sys
from pathlib import Path

import numpy as np
from math import factorial

sys.path += ["/opt/ros/humble/local/lib/python3.10/dist-packages", "/opt/ros/humble/lib/python3.10/site-packages"]
import pinocchio as pin  # noqa: E402

AQUI = Path(__file__).resolve().parent
model = pin.buildModelFromMJCF(str(Path(__file__).resolve().parents[2] / "hardware/model/so101_robonine.xml"))
model.armature = np.zeros(model.nv)                          # la inercia del rotor se IDENTIFICA, no se supone
data = model.createData()
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
NOMBRE = ["base", "hombro", "codo", "muneca", "giro"]
IQ = [model.joints[model.getJointId(n)].idx_q for n in ARM]
IV = [model.joints[model.getJointId(n)].idx_v for n in ARM]
CFG_Q = np.array([0.0, 90.0, -90.0, 0.0, 0.0])               # q_modelo = (cuentas - 2048)*360/4096 + CFG_Q  (config.yaml joint_map)
DT, EPS, VENTANA = 0.01, 0.05, 21
rad = lambda raw: np.radians((raw - 2048) * 360 / 4096 + CFG_Q)


def cargar(nivel):
    d = np.load(sorted((AQUI / "datos").glob(f"dyn_{nivel}_*.npz"))[-1])
    t = np.arange(0, d["t_lectura"][-1], DT)
    q = np.array([np.interp(t, d["t_lectura"], rad(d["lectura"][:, :, 0])[:, j]) for j in range(5)]).T
    u_t, u = d["t_orden"], rad(d["orden"])
    return dict(t=t, q=q, u_t=u_t, u=u)


def orden_en(D, retardo, j, t):
    return np.interp(t - retardo, D["u_t"], D["u"][:, j])


def filtrar(x, deriv=0):
    """Savitzky-Golay: polinomio cubico en una ventana movil (suaviza y deriva sin desfase)."""
    m = VENTANA // 2
    k = np.arange(-m, m + 1) * DT
    coef = np.linalg.pinv(np.vander(k, 4, increasing=True))[deriv] * factorial(deriv)
    una = lambda y: np.convolve(np.pad(y, m, mode="edge"), coef[::-1], mode="valid")
    return una(x) if x.ndim == 1 else np.array([una(x[:, j]) for j in range(x.shape[1])]).T


def cuerpo(q, v, a):
    Q, V, A = pin.neutral(model), np.zeros(model.nv), np.zeros(model.nv)
    out, grav = np.empty((len(q), 5)), np.empty((len(q), 5))
    for k in range(len(q)):
        Q[IQ], V[IV], A[IV] = q[k], v[k], a[k]
        out[k] = pin.rnea(model, data, Q, V, A)[IV]
        grav[k] = pin.computeGeneralizedGravity(model, data, Q)[IV]
    return out, grav


def preparar(D):
    q, v, a = filtrar(D["q"]), filtrar(D["q"], 1), filtrar(D["q"], 2)
    D.update(qf=q, v=v, a=a)
    D["rb"], D["g"] = cuerpo(q, v, a)
    return D


NOM = ["a", "Td", "J", "B", "F", "G"]
LIM = dict(a=(np.radians(0.6), np.radians(3.5)), Td=(0.0, 0.10), J=(0.002, 0.15), B=(0.0, 3.0), F=(0.0, 1.0), G=(0.0, 1.5), o=(-0.4, 0.4))
PARAMS = NOM + ["o"]
SUB = 5                                             # pasos de integracion por muestra (2 ms)
h = DT / SUB


def datos_junta(D, j):
    """Terminos del cuerpo rigido sobre la trayectoria medida, para ajustar cada junta por separado."""
    Q = pin.neutral(model); Mjj = np.empty(len(D["t"]))
    for k in range(len(Mjj)):
        Q[IQ] = D["qf"][k]
        Mjj[k] = pin.crba(model, data, Q)[IV[j], IV[j]]
    return dict(M=Mjj, ext=D["rb"][:, j] - Mjj * D["a"][:, j], g=np.abs(D["g"][:, j]))


def simular_junta(P, D, E, j):
    """P: (lote, 7) -> q simulada (lote, muestras)."""
    a, Td, J, B, F, G, o = P.T
    n = len(D["t"])
    tt = np.arange(n * SUB) * h
    U = np.array([np.interp(tt - d, D["u_t"], D["u"][:, j]) for d in Td])
    q = np.full(len(a), D["q"][0, j]); v = np.zeros(len(a))
    out = np.empty((len(a), n))
    for k in range(n):
        H, ext, g = E["M"][k] + J, E["ext"][k], E["g"][k]
        Fr = F + G * g
        for i in range(SUB):
            c_roce = Fr * np.tanh(np.abs(v) / EPS) / np.maximum(np.abs(v), 1e-4)            # friccion implicita: estable
            v = (H * v + h * ((U[:, k * SUB + i] - q) / a - ext - o)) / (H + h * (B + c_roce))
            q = q + h * v
        out[:, k] = q
    return out


def acotar(P):
    return np.array([[min(max(x, LIM[n][0]), LIM[n][1]) for x, n in zip(fila, PARAMS)] for fila in P])


def ajustar(j, juegos, iters=25):
    """Levenberg-Marquardt con jacobiano numerico (todas las perturbaciones se simulan a la vez)."""
    p = np.array([np.radians(1.55 if j else 2.4), 0.03, 0.02, 0.5, 0.15, 0.3, 0.0])
    paso = np.array([np.radians(0.03), 0.003, 0.002, 0.03, 0.01, 0.02, 0.01])
    real = np.concatenate([D["q"][:, j] for D, _ in juegos])
    resid = lambda P: np.concatenate([simular_junta(P, D, E[j], j) for D, E in juegos], axis=1) - real
    lam = 1e-2
    r = resid(p[None])[0]; costo = r @ r
    for _ in range(iters):
        P = acotar(np.array([p + paso * (np.arange(7) == k) for k in range(7)]))
        P2 = acotar(np.array([p - paso * (np.arange(7) == k) for k in range(7)]))
        Jm = (resid(P) - resid(P2)).T / np.maximum(np.diag(P - P2), 1e-12)
        A, gr = Jm.T @ Jm, Jm.T @ r
        cand = acotar(np.array([p - np.linalg.solve(A + l * np.diag(np.diag(A) + 1e-9), gr) for l in (lam / 10, lam, lam * 10, lam * 100)]))
        rc = resid(cand)
        k = int(np.argmin((rc ** 2).sum(1)))
        nuevo = (rc[k] ** 2).sum()
        if nuevo >= costo * 0.9995:
            lam *= 100
            if lam > 1e5:
                break
            continue
        p, r, costo, lam = cand[k], rc[k], nuevo, max(lam / 10 * 10 ** k, 1e-6)
    return p


train = [preparar(cargar(n)) for n in ("lento", "medio", "rapido")]
val = preparar(cargar("validacion"))
juegos = [(D, [datos_junta(D, j) for j in range(5)]) for D in train]
REC = slice(50, -10)

modelo = []
print("junta   | retardo | rigidez K | inercia J | viscosa B | seca F | F con carga G | offset")
for j in range(5):
    p = ajustar(j, juegos)
    m = dict(zip(PARAMS, map(float, p)))
    m["en_limite"] = [n for n in PARAMS if np.isclose(m[n], LIM[n][0], atol=1e-6) or np.isclose(m[n], LIM[n][1], atol=1e-6)]
    modelo.append(m)
    print(f"{NOMBRE[j]:7s} | {m['Td'] * 1000:4.0f} ms | {1 / m['a']:9.1f} | {m['J']:9.4f} | {m['B']:9.3f} | {m['F']:6.3f} | {m['G']:13.3f} | {m['o']:+.3f}"
          + (f"   (en el limite: {', '.join(m['en_limite'])})" if m["en_limite"] else ""), flush=True)


def simular(D):
    """Dinamica COMPLETA acoplada, solo con las ordenes."""
    p = {k: np.array([m[k] for m in modelo]) for k in PARAMS}
    q, v = D["q"][0].copy(), np.zeros(5)
    Q, V = pin.neutral(model), np.zeros(model.nv)
    n = len(D["t"])
    tt = np.arange(n * SUB) * h
    U = np.array([np.interp(tt - p["Td"][j], D["u_t"], D["u"][:, j]) for j in range(5)]).T
    out = np.empty((n, 5))
    for k in range(n * SUB):
        Q[IQ], V[IV] = q, v
        M = pin.crba(model, data, Q)
        M = np.triu(M) + np.triu(M, 1).T
        nle = pin.nonLinearEffects(model, data, Q, V)[IV]
        g = pin.computeGeneralizedGravity(model, data, Q)[IV]
        c_roce = (p["F"] + p["G"] * np.abs(g)) * np.tanh(np.abs(v) / EPS) / np.maximum(np.abs(v), 1e-4)
        H = M[np.ix_(IV, IV)] + np.diag(p["J"])
        v = np.linalg.solve(H + h * np.diag(p["B"] + c_roce), H @ v + h * ((U[k] - q) / p["a"] - nle - p["o"]))
        q = q + h * v
        if k % SUB == SUB - 1:
            out[k // SUB] = q
    return out


rms = lambda x: np.degrees(np.sqrt(np.mean(np.square(x), axis=0)))
en = lambda D, d: np.array([orden_en(D, d[j], j, D["t"]) for j in range(5)]).T
u_val = en(val, np.zeros(5))
retardos = [min(np.arange(0, 0.151, 0.005), key=lambda d: sum(np.sum((orden_en(D, d, j, D["t"]) - D["q"][:, j]) ** 2) for D in train)) for j in range(5)]
sim = simular(val)
filas = [("robot ideal: q = orden (solo cinematica)", u_val),
         ("solo retardo (sin fisica)", en(val, np.array(retardos))),
         ("modelo dinamico completo (M, C, g, friccion)", sim)]
print("\nVALIDACION: trayectoria no usada, simulada solo desde las ordenes. Error RMS en grados")
print(f"{'':46s}" + "".join(f"{n:>8s}" for n in NOMBRE))
for n, x in filas:
    print(f"{n:46s}" + "".join(f"{v:8.2f}" for v in rms((x - val['q'])[REC])))
print("retardo puro ajustado (ms):", [int(round(d * 1000)) for d in retardos])


def tcp(q):
    """Punta del gripper (mm) con el modelo cinematico de MuJoCo/Fusion: mismo TCP que usa el juego."""
    fid = model.getJointId("wrist_roll")
    Q = pin.neutral(model); out = []
    off = np.array(TCP_EN_JUNTA)
    for fila in q:
        Q[IQ] = fila
        pin.forwardKinematics(model, data, Q)
        out.append(data.oMi[fid].act(off))
    return np.array(out) * 1000


TCP_EN_JUNTA = json.loads((AQUI / "tcp_en_junta.json").read_text())
real = tcp(val["q"][REC])
errores_tcp = {}
for n, x in filas:
    d = np.linalg.norm(tcp(x[REC]) - real, axis=1)
    errores_tcp[n] = float(d.mean())
    print(f"punta, {n:46s}: error medio {d.mean():5.1f} mm | p95 {np.percentile(d, 95):5.1f} | max {d.max():5.1f}")
(AQUI / "modelo_dinamico.json").write_text(json.dumps(dict(juntas=dict(zip(ARM, modelo)), unidades="a rad/Nm, Td s, J kg m2, B Nm s/rad, F Nm, G -, o Nm",
    validacion_rms_deg={n: rms((x - val["q"])[REC]).tolist() for n, x in filas}, validacion_tcp_mm=errores_tcp), indent=1))
np.savez(AQUI / "validacion_sim.npz", t=val["t"], q=val["q"], sim=sim, orden=u_val)
