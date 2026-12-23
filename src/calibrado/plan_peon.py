#!/usr/bin/env python3
"""Agarrar un peon en una casilla y dejarlo en otra, con la cinematica calibrada. NO toca el robot. Escribe ref_peon.npz.
  <venv del juego>/python plan_peon.py "4,4>6,4"        (columna,fila 1..8 vistas desde detras del robot; varios: "4,4>6,4>3,3")"""
import json
import sys

import mujoco
import numpy as np

import comun as C
import modelo_cal as M

PLAY = [2058, 1876, 1979, 3082, 2061]
HZ, V = 100, 0.5
AGARRE, SUELTA, SOBRE = 27.0, 28.0, 85.0          # altura de la punta sobre el tablero (mm); peon de 39 mm
cal = M.Cal()
tab = json.loads((C.AQUI / "tablero.json").read_text())
Tbt, (SX, SY) = np.array(tab["T_base_tablero"]), tab["casilla"]
NORMAL = Tbt[:3, 2]


def casilla(txt):
    c, f = (int(v) for v in txt.split(","))
    assert 1 <= c <= 8 and 1 <= f <= 8, txt
    return (c - 4.5) * SX, (f - 4.5) * SY


def tramo(a, b, v=V):
    n = max(int(0.4 * HZ), int(np.abs(b - a).max() * 1.875 / v * HZ))
    u = np.linspace(0, 1, n)[1:, None]
    return a + (b - a) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)


def columna(x, y, bajo, alto, seg=2.5):
    """Bajada recta de arriba abajo sobre (x, y), con IK en cada muestra y la inclinacion lineal con la altura."""
    q_bajo, err, t0 = cal.resolver_en(Tbt, x, y, bajo)
    assert err < 0.5, err

    def resolver(h, t, q0):
        p = (Tbt @ np.array([x, y, h, 1.0]))[:3]
        fuera = np.array([p[0], p[1], 0.0]); fuera -= NORMAL * (fuera @ NORMAL); fuera /= np.linalg.norm(fuera)
        r = np.radians(t)
        return cal.ik(p, -NORMAL * np.cos(r) + fuera * np.sin(r), np.array([-1.0, 0, 0]), q0)

    u = np.linspace(0, 1, int(seg * HZ)); alturas = bajo + (alto - bajo) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
    for t1 in np.arange(t0, t0 + 31, 2.0):
        q, nodos, peor = q_bajo, [], 0.0
        for h in alturas:
            q, err, _ = resolver(h, t0 + (t1 - t0) * (h - bajo) / (alto - bajo), q)
            peor = max(peor, err); nodos.append(q)
            if err > 0.5:
                break
        if peor <= 0.5:
            return np.array(nodos)[::-1], t0
    raise AssertionError((x, y, peor))


def main():
    ruta = sys.argv[1].split(">")
    inicio = C.q_de_raw(PLAY)
    q, previo, eventos = [inicio[None]], inicio, []
    largo = lambda: sum(len(t) for t in q)
    for origen, destino in zip(ruta[:-1], ruta[1:]):
        for txt, bajo, accion, pausa in ((origen, AGARRE, "cerrar", 9.5), (destino, SUELTA, "abrir", 3.0)):
            x, y = casilla(txt)
            bajada, incl = columna(x, y, bajo, SOBRE)
            q.append(tramo(previo, bajada[0])); q.append(bajada)
            eventos.append((largo() + 40, accion, txt))
            q.append(np.repeat(bajada[-1:], int(pausa * HZ), 0))
            q.append(bajada[::-1]); previo = bajada[0]
            print(f"{accion:6s} en columna,fila {txt}: ({x:+.1f}, {y:+.1f}) mm del centro | punta a {bajo:.0f} mm | pinza inclinada {incl:.0f} deg")
    q.append(tramo(previo, inicio)); q.append(np.repeat(inicio[None], HZ // 2, 0))
    q = np.vstack(q)

    m, d = C.kin.model, C.kin.data
    mallas = []
    for g in range(m.ngeom):
        i = m.geom_dataid[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and i >= 0 and m.geom_bodyid[g] > 2:
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            mallas.append((g, v[:: max(1, len(v) // 400)]))

    def mas_bajo(x):
        cal.gripper(x)
        P = np.vstack([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in mallas]) * 1000
        return float(((P - Tbt[:3, 3]) @ NORMAL).min())

    bajo = min(mas_bajo(x) for x in q[::10])
    vel = np.degrees(np.abs(np.diff(q, axis=0)).max()) * HZ
    acel = np.degrees(np.abs(np.diff(q, 2, axis=0)).max()) * HZ ** 2
    # entre casillas, el peon colgado no debe rozar el tablero
    inv = np.linalg.inv(Tbt)
    viaje = []
    for k0, k1 in zip([e[0] for e in eventos[:-1]], [e[0] for e in eventos[1:]]):
        h = np.array([(inv @ cal.tcp(x))[2, 3] for x in q[k0:k1:10]])
        viaje.append(h.max())
    print(f"recorrido {len(q) / HZ:.0f} s | mallas CAD: minimo {bajo:.1f} mm sobre el tablero | vel max {vel:.0f} deg/s, acel {acel:.0f} | giro muneca max {np.degrees(np.abs(q[:, 4]).max()):.0f} deg")
    assert bajo > 2 and vel < 60 and acel < 400 and np.degrees(np.abs(q[:, 4]).max()) < 60
    np.savez(C.AQUI / "ref_peon.npz", q=q, play_raw=PLAY, ev_k=[e[0] for e in eventos], ev_accion=[e[1] for e in eventos], ev_casilla=[e[2] for e in eventos])


if __name__ == "__main__":
    main()
