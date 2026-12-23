#!/usr/bin/env python3
"""Ajusta y compara en SIMULACION las leyes del curso (curso.py), en modo puro e hibrido. NO toca el robot.
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 /usr/bin/python3 src/dinamica/curso_sim.py"""
import json
from multiprocessing import Pool

import numpy as np
import pinocchio as pin

import curso as K
import ley

SUB = 4
h = K.DT / SUB
REF = None
SIGMA = np.array(json.loads((K.AQUI / "controladores_sim.json").read_text())["ruido"])


def planta(semilla, carga):
    rng = np.random.default_rng(semilla)
    p = {k: v.copy() for k, v in K.M0.items()}
    for k, amp in (("a", 0.10), ("J", 0.5), ("B", 0.25), ("F", 0.3), ("G", 0.3), ("S", 0.3)):
        p[k] = p[k] * rng.uniform(1 - amp, 1 + amp, 5)
    p["J"] = np.maximum(p["J"], K.J_PISO)
    p["Td"] = np.clip(p["Td"] + rng.uniform(-0.01, 0.01, 5), 0, 0.1)
    p["o"] = p["o"] + rng.uniform(-0.04, 0.04, 5)
    p["carga"] = carga
    p["semilla"] = semilla
    return p


def simular(tarea):
    """(tipo, modo, ganancias, planta) -> (error punta mm, error vectorial, alta frecuencia de la orden en grados)."""
    tipo, modo, g, p = tarea
    r = REF
    if modo == "anterior":                       # mis controladores previos (ley.py), para compararlos en la MISMA planta
        ctrl = ley.Control(tipo, dict(np.load(K.AQUI / "ctrl_prueba.npz")), {tipo: g})
    else:
        ctrl = K.Control(tipo, modo, r, g)
    R = K.Rigido()
    rng = np.random.default_rng(p["semilla"] + 1)
    n = len(r["q"])
    q, v, z, dist = r["q"][0].copy(), np.zeros(5), np.zeros(5), np.zeros(5)
    cola = [r["q"][0].copy()] * 16
    u_prev = r["q"][0].copy()
    err, U = np.empty(n), np.empty((n, 5))
    rho = np.exp(-K.DT / 0.2)
    for k in range(n):
        qm = np.round(q / K.CUENTA) * K.CUENTA
        u = np.round(ctrl.paso(k, qm) / K.CUENTA) * K.CUENTA
        U[k] = u - r["q"][k]
        cola = cola[1:] + [u]
        i0 = np.clip(15 - p["Td"] / K.DT, 0, 15)
        lo = np.floor(i0).astype(int); w = i0 - lo
        ud = np.array([(1 - w[j]) * cola[lo[j]][j] + w[j] * cola[min(lo[j] + 1, 15)][j] for j in range(5)])
        du = (u - u_prev) / K.DT; u_prev = u
        dist = rho * dist + np.sqrt(1 - rho ** 2) * SIGMA * rng.standard_normal(5)
        M = R.M(q)
        nle = R.nle(q, v)
        g_ = R.g(q)
        x, _, Jx, _ = R.punta(q, v)
        if p["carga"]:
            extra = p["carga"] * 9.81 * Jx[2]
            nle, g_ = nle + extra, g_ + extra
        H = M + np.diag(p["J"])
        Fr = p["F"] + p["G"] * np.abs(g_)
        for _ in range(SUB):
            Fv = Fr * (1 + p["S"] * np.exp(-((v / p["vs"]) ** 2)))
            z = np.clip(z + h * v / p["delta"], -1, 1)
            amort = p["B"] + np.where(np.abs(z) < 0.999, h * Fv / p["delta"], 0.0)
            tau = (ud - q) / p["a"] + p["Du"] * du - nle - p["o"] - dist - Fv * z
            v = np.linalg.solve(H + h * np.diag(amort), H @ v + h * tau)
            q = q + h * v
        if not np.all(np.isfinite(q)) or np.abs(q - r["q"][k]).max() > 0.6:
            return np.full(n, 999.0), 99.0
        err[k] = np.linalg.norm(R.punta(q, v)[0] - r["x"][k]) * 1000
    ker = np.ones(21) / 21
    hf = np.array([U[:, j] - np.convolve(np.pad(U[:, j], 10, mode="edge"), ker, mode="valid") for j in range(5)])
    return err, float(np.degrees(np.sqrt(np.mean(hf ** 2))))


def metricas(err):
    quieto = REF["quieto"]
    asent, c = np.zeros(len(quieto), bool), 0
    for i, x in enumerate(quieto):
        c = c + 1 if x else 0
        asent[i] = c > 40
    return err[asent], err[~quieto]


ESPACIOS = dict(pdg=dict(kp=(20, 2000), kd=(0, 40)), tc=dict(kp=(10, 900), zeta=(0.4, 1.6), ki=(0, 3000)),
                slotine=dict(lam=(2, 18), kd=(2, 40), gamma=(0, 3)), smc_sgn=dict(lam=(2, 18), kd=(2, 40), rho=(0, 0.2)),
                smc_sat=dict(lam=(2, 18), kd=(2, 40), rho=(0, 0.4), phi=(0.1, 2.0)), rid=dict(kp=(10, 900), zeta=(0.4, 1.6), rho=(0, 60), phi=(0.02, 1.0)),
                imp=dict(kx=(30, 900), zeta=(0.4, 1.6), kn=(5, 300)))
NOMBRES = dict(pdg="PD + gravedad (t.0)", tc="Torque calculado + PID (t.0)", slotine="Adaptativo Slotine-Li, 70 par. (d.23)", smc_sgn="Modos deslizantes con signo (d.27)",
               smc_sat="Modos deslizantes suavizado", rid="Dinamica inversa robusta (d.28)", imp="Impedancia, Md = Mx (t.3)")


def iniciar():
    global REF
    d = np.load(K.AQUI / "ref_prueba.npz")
    REF = K.preparar(d["q"])
    REF["quieto"] = d["quieto"]


def main():
    iniciar()
    rng = np.random.default_rng(3)
    ajuste = [planta(1, 0.0), planta(2, 0.14)]
    N = 48
    mejores = {}
    with Pool(28, initializer=iniciar) as pool:
        for tipo, esp in ESPACIOS.items():
            for modo in ("puro", "hibrido"):
                cand = [{k: float(rng.uniform(*lim)) for k, lim in esp.items()} for _ in range(N)]
                res = pool.map(simular, [(tipo, modo, c, p) for c in cand for p in ajuste], chunksize=1)
                notas = []
                for i in range(N):
                    par = res[i * len(ajuste):(i + 1) * len(ajuste)]
                    ll = np.concatenate([metricas(e)[0] for e, _ in par]); mv = np.concatenate([metricas(e)[1] for e, _ in par])
                    notas.append(np.percentile(ll, 98) + 0.5 * np.percentile(mv, 98) + 8 * max(h_ for _, h_ in par))
                i = int(np.argmin(notas))
                mejores[(tipo, modo)] = (cand[i], notas[i])
                print(f"  ajustado {NOMBRES[tipo]:40s} {modo:8s} nota {notas[i]:7.2f}", flush=True)
        salida = {}
        for etiqueta, carga in (("SIN carga", 0.0), ("CON 140 g desconocidos", 0.14)):
            pruebas = [planta(100 + i, carga) for i in range(12)]
            print(f"\n{etiqueta}: 12 plantas no usadas para ajustar (mm)")
            print(f"{'controlador':40s} {'modo':8s} {'LLEGAR media':>12s} {'max':>6s} | {'MOVIENDOSE p95':>14s} {'max':>6s} | vibracion orden")
            for (tipo, modo), (g, _) in mejores.items():
                res = pool.map(simular, [(tipo, modo, g, p) for p in pruebas], chunksize=1)
                ll = np.concatenate([metricas(e)[0] for e, _ in res]); mv = np.concatenate([metricas(e)[1] for e, _ in res])
                vib = float(np.mean([h_ for _, h_ in res]))
                salida[f"{etiqueta}|{tipo}|{modo}"] = dict(llegada_media=float(ll.mean()), llegada_max=float(ll.max()), mov_p95=float(np.percentile(mv, 95)), mov_max=float(mv.max()), vib=vib)
                print(f"{NOMBRES[tipo]:40s} {modo:8s} {ll.mean():12.2f} {ll.max():6.1f} | {np.percentile(mv, 95):14.2f} {mv.max():6.1f} | {vib:.3f}", flush=True)
    (K.AQUI / "curso_sim.json").write_text(json.dumps(dict(ganancias={f"{t}|{m}": g for (t, m), (g, _) in mejores.items()}, resultados=salida), indent=1))


if __name__ == "__main__":
    main()
