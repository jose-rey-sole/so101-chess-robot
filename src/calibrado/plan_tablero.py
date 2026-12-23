#!/usr/bin/env python3
"""Posturas para mirar el tablero con la camara de muneca (cinematica calibrada). NO toca el robot. Escribe plan_tablero.json."""
import json

import mujoco
import numpy as np

import comun as C
import modelo_cal as M

N = 24
PLAY = [2058, 1876, 1979, 3082, 2061]
APROX = np.radians([0.0, 3.0, 3.0, 3.0, 0.0])
RANGOS = np.radians([[-35, 35], [15, 110], [-135, -15], [-25, 95], [-50, 50]])
LIM_RAW = [(766, 3471), (766, 3275), (871, 3101), (811, 3227), (0, 4095)]
cal = M.Cal()
tab = json.loads((C.AQUI / "tablero_fija.json").read_text())
Tbt, (SX, SY) = np.array(tab["T_base_tablero"]), tab["casilla"]
ESQ = np.array([[(i - 3) * SX, (j - 3) * SY, 0] for j in range(7) for i in range(7)], float)
m, d = C.kin.model, C.kin.data
MALLAS = []
for g in range(m.ngeom):
    i = m.geom_dataid[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and i >= 0 and m.geom_bodyid[g] > 2:
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        MALLAS.append((g, v[:: max(1, len(v) // 250)]))


def espacio(q):
    """-> (punto mas bajo sobre el tablero, mas alto, choques consigo mismo) con la cinematica calibrada."""
    cal.gripper(q)
    mujoco.mj_collision(m, d)
    P = np.vstack([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in MALLAS]) * 1000
    alt = (P - Tbt[:3, 3]) @ Tbt[:3, 2]
    choque = {tuple(sorted((m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]))) for c in d.contact[:d.ncon] if c.dist < -0.001}
    return alt.min(), alt.max(), choque


BASE = espacio(np.radians([0, 75, -96, 91, 0]))[2]


def seguro(q, margen=40.0):
    bajo, alto, choque = espacio(q)
    return bajo >= margen and alto <= 320 and not (choque - BASE) and np.all(q > C.kin.lo + 0.05) and np.all(q < C.kin.hi - 0.05)


def vista(q):
    Tbg = cal.gripper(q)
    Tc = Tbg @ cal.Tgc
    h = (Tc[:3, 3] - Tbt[:3, 3]) @ Tbt[:3, 2]
    angulo = np.degrees(np.arccos(np.clip(-Tc[:3, 2] @ Tbt[:3, 2], -1, 1)))
    if not (110 < h < 290 and angulo < 42):
        return np.zeros(49, bool)
    px, z = C.proyectar(ESQ, Tbg, cal.Tgc, Tbt)
    return C.visibles(px, z, margen=30)


def main():
    rng = np.random.default_rng(3)
    cands = []
    for _ in range(150000):
        q = rng.uniform(RANGOS[:, 0], RANGOS[:, 1])
        v = vista(q)
        if v.sum() < 10:
            continue
        raw = C.raw_de_q(q)
        if all(lo + 15 <= r <= hi - 15 for r, (lo, hi) in zip(raw, LIM_RAW)) and seguro(q) and seguro(q + APROX):
            cands.append((q, v))
            if len(cands) >= 900:
                break
    # elegir: cubrir primero las esquinas menos vistas, con posturas distintas entre si
    X = np.array([c[0] for c in cands]) / np.radians([35, 45, 55, 55, 50])
    V = np.array([c[1] for c in cands], float)
    visto, sel, lejos = np.zeros(49), [], np.full(len(cands), 3.0)
    while len(sel) < N:
        puntos = (V / (1 + visto)).sum(1) / 6 + lejos
        puntos[sel] = -1
        i = int(np.argmax(puntos))
        sel.append(i); visto += V[i]
        lejos = np.minimum(lejos, np.linalg.norm(X - X[i], axis=1))
    camino = lambda a, b: all(seguro(a + s * (b - a), margen=30.0) for s in np.linspace(0, 1, 14))
    previo = C.q_de_raw(PLAY)
    pend, plan, usadas = [cands[i] for i in sel], [], []
    while pend:
        pend.sort(key=lambda c: np.abs(c[0] + APROX - previo).max())
        for k, c in enumerate(pend):
            if camino(previo, c[0] + APROX) and camino(c[0] + APROX, c[0]):
                pend.pop(k)
                plan.append(dict(aprox=C.raw_de_q(c[0] + APROX), raw=C.raw_de_q(c[0]), marcas=0, dianas=int(c[1].sum())))
                usadas.append(c); previo = c[0]
                break
        else:
            break
    assert camino(previo, C.q_de_raw(PLAY)), "el regreso no es seguro"
    q = np.array([c[0] for c in usadas])
    cuenta = np.array([c[1] for c in usadas]).sum(0)
    print(f"plan: {len(plan)} posturas | esquinas por foto: mediana {int(np.median([p['dianas'] for p in plan]))} | cada una de las 49 se ve entre {cuenta.min()} y {cuenta.max()} veces")
    print(f"punto mas bajo {min(espacio(x)[0] for x in q):.0f} mm sobre el tablero | mas alto {max(espacio(x)[1] for x in q):.0f} mm | recorrido por junta (deg) {np.round(np.degrees(q.max(0) - q.min(0))).astype(int).tolist()}")
    print(f"giro del brazo a los lados: {np.degrees(q[:, 0].min()):+.0f} a {np.degrees(q[:, 0].max()):+.0f} deg | giro de muneca max {np.degrees(np.abs(q[:, 4]).max()):.0f} deg")
    (C.AQUI / "plan_tablero.json").write_text(json.dumps(dict(posturas=plan, play=PLAY), indent=1))


if __name__ == "__main__":
    main()
