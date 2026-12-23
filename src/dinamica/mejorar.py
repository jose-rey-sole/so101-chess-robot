#!/usr/bin/env python3
"""Mejora del modelo dinamico: compara estructuras y anade una correccion aprendida. NO toca el robot.   /usr/bin/python3 src/dinamica/mejorar.py
La estructura se ELIGE dejando fuera una trayectoria de ajuste cada vez (lento/medio/rapido). 'validacion' solo se usa para reportar."""
import json
from math import factorial
from pathlib import Path

import numpy as np
import pinocchio as pin

AQUI = Path(__file__).resolve().parent
model = pin.buildModelFromMJCF(str(Path(__file__).resolve().parents[2] / "hardware/model/so101_robonine.xml"))
model.armature = np.zeros(model.nv)
data = model.createData()
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
NOMBRE = ["base", "hombro", "codo", "muneca", "giro"]
IQ = [model.joints[model.getJointId(n)].idx_q for n in ARM]
IV = [model.joints[model.getJointId(n)].idx_v for n in ARM]
JR = model.getJointId("wrist_roll")
TCP = np.array(json.loads((AQUI / "tcp_en_junta.json").read_text()))
CFG_Q = np.array([0.0, 90.0, -90.0, 0.0, 0.0])
rad = lambda raw: np.radians((raw - 2048) * 360 / 4096 + CFG_Q)
DT, SUB, VENTANA = 0.01, 5, 21
h = DT / SUB
N = 2000
REC = slice(50, -10)

#          nombre: (inicial, min, max, paso numerico)
PAR = dict(a=(np.radians(1.6), np.radians(0.6), np.radians(3.5), np.radians(0.03)), Td=(0.03, 0.0, 0.10, 0.002), J=(0.02, -0.008, 0.15, 0.002),
           B=(0.6, 0.0, 3.0, 0.03), F=(0.15, 0.0, 1.0, 0.01), G=(0.4, 0.0, 1.5, 0.02), o=(0.02, -0.4, 0.4, 0.01),
           delta=(np.radians(0.3), np.radians(0.02), np.radians(3.0), np.radians(0.03)),      # recorrido para invertir la friccion
           Du=(0.0, -2.0, 2.0, 0.03),                                                        # accion sobre la velocidad de la orden
           S=(0.2, 0.0, 2.0, 0.03), vs=(0.15, 0.02, 1.0, 0.01),                                # Stribeck
           zm=(np.radians(0.05), 0.0, np.radians(1.0), np.radians(0.02)))                     # zona muerta del servo
BASE = ["a", "Td", "J", "B", "F", "G", "o"]
ESTRUCTURAS = {"Stribeck (ronda 1)": BASE + ["delta", "Du", "S", "vs"],
               "Stribeck + zona muerta": BASE + ["delta", "Du", "S", "vs", "zm"]}
CORRECCIONES = {"ninguna": None, "lineal": (0, 3.0), "lineal fuerte": (0, 30.0), "no lineal 60": (60, 3.0), "no lineal 200": (200, 10.0)}


def filtrar(x, d=0):
    m = VENTANA // 2
    coef = np.linalg.pinv(np.vander(np.arange(-m, m + 1) * DT, 4, increasing=True))[d] * factorial(d)
    return np.array([np.convolve(np.pad(x[:, j], m, mode="edge"), coef[::-1], mode="valid") for j in range(x.shape[1])]).T


def cargar(nivel):
    d = np.load(AQUI / "datos" / nivel if nivel.endswith(".npz") else sorted((AQUI / "datos").glob(f"dyn_{nivel}_*.npz"))[-1])
    t = np.arange(N) * DT
    q = np.array([np.interp(t, d["t_lectura"], rad(d["lectura"][:, :, 0])[:, j]) for j in range(5)]).T
    tf = np.arange(N * SUB) * h
    uf = np.array([np.interp(tf, d["t_orden"], rad(d["orden"])[:, j]) for j in range(5)]).T
    qf, v, a = filtrar(q), filtrar(q, 1), filtrar(q, 2)
    Q, V, A = pin.neutral(model), np.zeros(model.nv), np.zeros(model.nv)
    M, ext, g = np.empty((N, 5)), np.empty((N, 5)), np.empty((N, 5))
    for k in range(N):
        Q[IQ], V[IV], A[IV] = qf[k], v[k], a[k]
        M[k] = np.diag(pin.crba(model, data, Q))[IV]
        ext[k] = pin.rnea(model, data, Q, V, A)[IV] - M[k] * a[k]
        g[k] = np.abs(pin.computeGeneralizedGravity(model, data, Q))[IV]
    return dict(t=t, q=q, uf=uf, M=M, ext=ext, g=g)


def simular(P, nombres, juegos):
    """P: (lote, 5 juntas, n parametros). Juntas desacopladas. -> (lote, juegos, N, 5)"""
    L, R = P.shape[0], len(juegos)
    p = {n: np.full((L, 5), PAR[n][0] if n not in ("delta", "Du", "S", "zm") else 0.0) for n in PAR}
    for i, n in enumerate(nombres):
        p[n] = P[:, :, i]
    memoria = "delta" in nombres
    nf = N * SUB
    idx = np.clip(np.arange(nf)[:, None, None] - p["Td"] / h, 0, nf - 1)            # (nf, L, 5)
    i0 = np.floor(idx).astype(np.int32); w = idx - i0; i1 = np.minimum(i0 + 1, nf - 1)
    col = np.arange(5)
    U = np.stack([(1 - w) * D["uf"][i0, col] + w * D["uf"][i1, col] for D in juegos], axis=2)      # (nf, L, R, 5)
    dU = np.zeros_like(U); dU[1:] = (U[1:] - U[:-1]) / h
    M = np.stack([D["M"] for D in juegos], 1); ext = np.stack([D["ext"] for D in juegos], 1); g = np.stack([D["g"] for D in juegos], 1)
    p = {n: v[:, None, :] for n, v in p.items()}                                      # (L, 1, 5)
    q = np.broadcast_to(np.stack([D["q"][0] for D in juegos])[None], (L, R, 5)).copy()
    v = np.zeros_like(q); z = np.zeros_like(q)
    out = np.empty((N, L, R, 5))
    for k in range(N):
        H = np.maximum(M[k][None] + p["J"], 0.002)
        Fr = p["F"] + p["G"] * g[k][None]
        for i in range(SUB):
            m = k * SUB + i
            Fv = Fr * (1 + p["S"] * np.exp(-((v / p["vs"]) ** 2))) if "S" in nombres else Fr
            e = U[m] - q
            e = np.sign(e) * np.maximum(np.abs(e) - p["zm"], 0.0)
            tau = e / p["a"] + p["Du"] * dU[m] - ext[k][None] - p["o"]
            if memoria:
                z = np.clip(z + h * v / p["delta"], -1, 1)
                amort = p["B"] + np.where(np.abs(z) < 0.999, h * Fv / p["delta"], 0.0)
                tau = tau - Fv * z
            else:
                amort = p["B"] + Fv * np.tanh(np.abs(v) / 0.05) / np.maximum(np.abs(v), 1e-4)
            v = (H * v + h * tau) / (H + h * amort)
            q = q + h * v
        out[k] = q
    return out.transpose(1, 2, 0, 3)


def ajustar(nombres, juegos, iters=22):
    """Levenberg-Marquardt, las 5 juntas a la vez (son independientes)."""
    n = len(nombres)
    lo, hi, paso = (np.array([PAR[x][i] for x in nombres]) for i in (1, 2, 3))
    p = np.tile([PAR[x][0] for x in nombres], (5, 1)).astype(float)
    real = np.stack([D["q"] for D in juegos])                                          # (R, N, 5)
    res = lambda P: (simular(P, nombres, juegos) - real[None])[:, :, REC].reshape(len(P), -1, 5)
    lam = np.full(5, 1e-2)
    r = res(p[None])[0]; costo = (r ** 2).sum(0)
    for _ in range(iters):
        E = np.eye(n) * paso
        P = np.clip(np.stack([p + E[k] for k in range(n)] + [p - E[k] for k in range(n)]), lo, hi)
        rr = res(P)
        den = np.stack([P[k, :, k] - P[n + k, :, k] for k in range(n)], 1)              # (5, n)
        Jm = (rr[:n] - rr[n:]).transpose(1, 0, 2) / np.maximum(den.T[None], 1e-12)      # (muestras, n, 5)
        cand = np.empty((4, 5, n))
        for j in range(5):
            A = Jm[:, :, j].T @ Jm[:, :, j]; gr = Jm[:, :, j].T @ r[:, j]
            for c, f in enumerate((0.1, 1.0, 10.0, 100.0)):
                cand[c, j] = np.clip(p[j] - np.linalg.solve(A + lam[j] * f * np.diag(np.diag(A) + 1e-6), gr), lo, hi)
        rc = res(cand)
        cc = (rc ** 2).sum(1)                                                            # (4, 5)
        for j in range(5):
            c = int(np.argmin(cc[:, j]))
            if cc[c, j] < costo[j] * 0.9999:
                p[j], r[:, j], costo[j] = cand[c, j], rc[c, :, j], cc[c, j]
                lam[j] = max(lam[j] * (0.1, 1.0, 10.0, 100.0)[c] / 3, 1e-6)
            else:
                lam[j] = min(lam[j] * 100, 1e6)
    return p


def rasgos(D, sim, j):
    """Senales disponibles SIN mirar al robot real: ordenes (con historia) y estado simulado."""
    u = D["uf"][::SUB, j]
    lag = lambda k: u[np.maximum(np.arange(N) - k, 0)]
    v = np.gradient(sim[:, j], DT); a = np.gradient(v, DT)
    du = [(lag(k) - sim[:, j]) for k in (0, 2, 4, 7, 11, 16, 25)]
    return np.array(du + [v, a, np.tanh(v / 0.05), D["g"][:, j], D["g"][:, j] * np.tanh(v / 0.05), sim[:, j], np.ones(N)]).T


def corregir(juegos_aj, sims_aj, juego, sim, conf):
    """Aprende el error que deja la fisica. conf = (n rasgos no lineales aleatorios, regularizacion)."""
    if conf is None:
        return sim
    ocultas, ridge = conf
    todos_aj = [[rasgos(D, s, j) for j in range(5)] for D, s in zip(juegos_aj, sims_aj)]
    todos = [rasgos(juego, sim, j) for j in range(5)]
    out = sim.copy()
    for j in range(5):
        cruz = lambda F: np.c_[F[j], F[0][:, [0, 7, 8]], F[1][:, [0, 7]], F[2][:, [0, 7]]]        # acoplamiento con base, hombro y codo
        X = np.vstack([cruz(F)[REC] for F in todos_aj])
        y = np.concatenate([(D["q"][:, j] - s[:, j])[REC] for D, s in zip(juegos_aj, sims_aj)])
        media, esc = X.mean(0), X.std(0) + 1e-9
        W = np.random.default_rng(5 + j).normal(0, 0.4, (X.shape[1], ocultas))
        sesgo = np.random.default_rng(50 + j).uniform(-1, 1, ocultas)
        fi = lambda A: (lambda Z: np.c_[Z, np.tanh(Z @ W + sesgo), np.ones(len(Z))])((A - media) / esc)
        Z = fi(X)
        coef = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ y)
        out[:, j] += fi(cruz(todos)) @ coef
    return out


def punta(q):
    Q, o = pin.neutral(model), np.empty((len(q), 3))
    for k, x in enumerate(q):
        Q[IQ] = x
        pin.forwardKinematics(model, data, Q)
        o[k] = data.oMi[JR].act(TCP)
    return o * 1000


def error_punta(D, sim):
    return np.linalg.norm(punta(sim[REC]) - punta(D["q"][REC]), axis=1)


def main():
    aj = [cargar(n) for n in ("lento", "medio", "rapido")]
    val = cargar("validacion")
    print("SELECCION: error medio de la punta (mm) en la trayectoria de ajuste dejada fuera")
    notas = {}
    for nombre, nom in ESTRUCTURAS.items():
        errores = {k: [] for k in CORRECCIONES}
        for fuera in range(3):
            dentro = [D for i, D in enumerate(aj) if i != fuera]
            p = ajustar(nom, dentro)
            sims = simular(p[None], nom, dentro + [aj[fuera]])[0]
            for k, conf in CORRECCIONES.items():
                errores[k].append(error_punta(aj[fuera], corregir(dentro, sims[:-1], aj[fuera], sims[-1], conf)).mean())
        for k in CORRECCIONES:
            notas[(nombre, k)] = float(np.mean(errores[k]))
        print(f"  {nombre:26s}" + "".join(f" | {k} {np.mean(v):.2f}" for k, v in errores.items()), flush=True)
    nombre, corr = min(notas, key=notas.get)
    print(f"\nElegido: {nombre}, correccion {corr}")
    nom = ESTRUCTURAS[nombre]
    p = ajustar(nom, aj, iters=30)
    sims = simular(p[None], nom, aj + [val])[0]
    print("\nVALIDACION (no usada para ajustar ni para elegir)")
    guardado = {}
    for etiqueta, s_ in (("solo fisica", sims[-1]), (f"fisica + correccion {corr}", corregir(aj, sims[:-1], val, sims[-1], CORRECCIONES[corr]))):
        d = error_punta(val, s_)
        rms = np.degrees(np.sqrt(np.mean((s_ - val["q"])[REC] ** 2, 0)))
        print(f"{etiqueta:36s} punta media {d.mean():.2f} mm | p95 {np.percentile(d, 95):.2f} | max {d.max():.2f} | por encima de 3 mm: {100 * (d > 3).mean():.1f} % | " + " ".join(f"{a} {b:.2f}" for a, b in zip(NOMBRE, rms)))
        guardado[etiqueta] = dict(punta_media=float(d.mean()), p95=float(np.percentile(d, 95)), max=float(d.max()))
    (AQUI / "modelo_mejorado.json").write_text(json.dumps(dict(estructura=nombre, correccion=corr, parametros={a: dict(zip(nom, map(float, p[j]))) for j, a in enumerate(ARM)},
                                                              validacion=guardado, seleccion={f"{a} | {b}": v for (a, b), v in notas.items()}), indent=1))


if __name__ == "__main__":
    main()
