#!/usr/bin/env python3
"""Planifica las posturas de captura. NO toca el robot. Escribe plan_calib.json.
  PYTHONDONTWRITEBYTECODE=1 <venv del juego>/python src/calibrado/plan_calib.py"""
import json

import mujoco
import numpy as np

import comun as C

N_TOTAL, N_CON_MARCA = 60, 28
APROX = np.radians([0.0, 3.0, 3.0, 3.0, 0.0])                       # se llega siempre desde este mismo lado (holgura)
RANGOS = np.radians([[-35, 35], [15, 110], [-135, -15], [-25, 95], [-55, 55]])
LIM_RAW = [(766, 3471), (766, 3275), (871, 3101), (811, 3227), (0, 4095)]
Tgc, Tbs = C.inicial()
Z_HOJA = float(Tbs[2, 3])

VERT = []
for g in range(C.kin.model.ngeom):
    i = C.kin.model.geom_dataid[g]
    m = C.kin.model
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and i >= 0 and m.geom_bodyid[g] > 2:
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        VERT.append((g, v[:: max(1, len(v) // 300)]))


def espacio(q):
    d = C.kin.data
    d.qpos[C.kin.qadr] = q
    mujoco.mj_forward(C.kin.model, d)
    P = np.vstack([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in VERT]) * 1000
    choque = {tuple(sorted((C.kin.model.geom_bodyid[c.geom1], C.kin.model.geom_bodyid[c.geom2]))) for c in d.contact[:d.ncon] if c.dist < -0.001}
    return P[:, 2].min(), P[:, 2].max(), np.hypot(P[:, 0], P[:, 1]).max(), choque


BASE_CHOQUE = espacio(np.radians([0, 75, -96, 91, 0]))[3]


def seguro(q, margen=35.0):
    bajo, alto, lejos, choque = espacio(q)
    return bajo >= Z_HOJA + margen and alto <= 325 and lejos <= 400 and not (choque - BASE_CHOQUE) and np.all(q > C.kin.lo + 0.05) and np.all(q < C.kin.hi - 0.05)


def vista(q):
    Tbg = C.gripper(q)
    Tcam = Tbg @ Tgc
    dist = np.linalg.norm(Tcam[:3, 3] - Tbs[:3, 3])
    eje = Tcam[:3, 2]
    angulo = np.degrees(np.arccos(np.clip(-eje @ Tbs[:3, 2], -1, 1)))
    if not (110 < np.linalg.norm(Tcam[2, 3] - Z_HOJA) < 320 and angulo < 48 and dist < 380):
        return 0, 0
    px, z = C.proyectar(C.PUNTOS, Tbg, Tgc, Tbs)
    n = int(C.visibles(px, z).sum())
    marcas = 0
    for corners in C.MARCAS.values():
        px, z = C.proyectar(corners, Tbg, Tgc, Tbs)
        marcas += bool(C.visibles(px, z, margen=45).all())
    return n, marcas


def lejanas(cands, n, ya):
    X = np.array([c[0] for c in cands]) / np.radians([35, 45, 55, 55, 55])
    sel = list(ya)
    d = np.full(len(X), np.inf)
    for i in sel:
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    while len(sel) < n:
        i = int(np.argmax(d)) if sel else 0
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return sel


def main():
    rng = np.random.default_rng(0)
    cands = []
    for _ in range(120000):
        q = rng.uniform(RANGOS[:, 0], RANGOS[:, 1])
        n, m = vista(q)
        if n < 10:
            continue
        raw = C.raw_de_q(q)
        if any(not lo + 15 <= r <= hi - 15 for r, (lo, hi) in zip(raw, LIM_RAW)):
            continue
        cands.append((q, n, m))
        if len(cands) >= 5000:
            break
    # comprobar seguridad (mas lento) solo de las candidatas
    cands = [c for c in cands if seguro(c[0]) and seguro(c[0] + APROX)]
    con = [c for c in cands if c[2] >= 1]
    print(f"candidatas seguras: {len(cands)} (con marca de esquina: {len(con)})")
    elegidas = [con[i] for i in lejanas(con, min(N_CON_MARCA, len(con)), [])]
    todas = elegidas + cands
    elegidas = [todas[i] for i in lejanas(todas, N_TOTAL, range(len(elegidas)))]
    # ordenar por cercania desde PLAY y descartar las que no tengan un camino seguro
    previo = C.q_de_raw([2058, 1876, 1979, 3082, 2061])
    pendientes, plan = list(elegidas), []
    camino = lambda a, b: all(seguro(a + s * (b - a), margen=25.0) for s in np.linspace(0, 1, 14))
    while pendientes:
        pendientes.sort(key=lambda c: np.abs(c[0] + APROX - previo).max())
        for k, c in enumerate(pendientes):
            if camino(previo, c[0] + APROX) and camino(c[0] + APROX, c[0]):
                pendientes.pop(k)
                plan.append(dict(aprox=C.raw_de_q(c[0] + APROX), raw=C.raw_de_q(c[0]), dianas=c[1], marcas=c[2]))
                previo = c[0]
                break
        else:
            break
    vuelta = camino(previo, C.q_de_raw([2058, 1876, 1979, 3082, 2061]))
    q = np.array([C.q_de_raw(p["raw"]) for p in plan])
    extremos = [espacio(x) for x in q]
    print(f"plan: {len(plan)} posturas ({sum(p['marcas'] > 0 for p in plan)} con marca) | dianas por foto: mediana {int(np.median([p['dianas'] for p in plan]))}")
    print(f"punto mas bajo {min(e[0] for e in extremos) - Z_HOJA:.0f} mm sobre la hoja | mas alto {max(e[1] for e in extremos):.0f} mm | regreso seguro: {vuelta}")
    print("recorrido por junta (deg):", np.round(np.degrees(q.max(0) - q.min(0))).astype(int).tolist())
    (C.AQUI / "plan_calib.json").write_text(json.dumps(dict(posturas=plan, play=[2058, 1876, 1979, 3082, 2061]), indent=1))


if __name__ == "__main__":
    main()
