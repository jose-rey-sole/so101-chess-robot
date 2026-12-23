#!/usr/bin/env python3
"""Las 64 casillas en espiral de afuera hacia adentro (a1->h1->h8->a8->a2, luego b2...). NO toca el robot.
  <venv del juego>/python plan_espiral.py mirar     -> ref_espiral.npz   (se detiene sobre cada casilla y mide)
  <venv del juego>/python plan_espiral.py verificar -> ref_verifica.npz  (baja a 29 mm aplicando mapa.json)
El robot juega con negras: desde detras del robot, columna = h..a y fila 1 (cercana) = la 8."""
import json
import sys

import mujoco
import numpy as np

import comun as C
import plan_mirar as PM
import plan_peon as P
import ubicar_tablero as U

cal, Tbt = P.cal, P.Tbt
ALTO_V = 32.0                       # altura de la verificacion (29 dejaba las yemas muy justas con la pinza inclinada)


def espiral():
    out = []
    for n in range(4):
        a, b = n, 7 - n                                       # indices de columna (0=a) y de fila (0=1)
        out += [(c, a) for c in range(a, b + 1)]              # fila 1: a -> h
        out += [(b, r) for r in range(a + 1, b + 1)]          # columna h: 1 -> 8
        out += [(c, b) for c in range(b - 1, a - 1, -1)]      # fila 8: h -> a
        out += [(a, r) for r in range(b - 1, a, -1)]          # columna a: 8 -> 2
    return [f"{'abcdefgh'[c]}{r + 1}" for c, r in out]


def xy(nombre):
    col = 8 - "abcdefgh".index(nombre[0]); fila = 9 - int(nombre[1])
    return P.casilla(f"{col},{fila}")


def cruces(q):
    px, z = C.proyectar(U.ESQ, cal.gripper(q), cal.Tgc, Tbt)
    return int(C.visibles(px, z, margen=30).sum())


def postura(x, y, alto, q0=None, inclinaciones=(0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)):
    q, err, incl = cal.resolver_en(Tbt, x, y, alto, inclinaciones=inclinaciones, q0=q0)
    ok = err < 0.8 and abs(q[4]) < np.radians(60) and np.all(q > C.kin.lo + 0.03) and np.all(q < C.kin.hi - 0.03)
    return q, ok, incl


m, d = C.kin.model, C.kin.data
MALLAS = [(g, m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]][::4])
          for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] >= 0 and m.geom_bodyid[g] > 2]


def mas_bajo(q):
    cal.gripper(q)
    return min(float((((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]) * 1000 - Tbt[:3, 3]) @ Tbt[:3, 2]).min()) for g, v in MALLAS)


def main():
    modo = sys.argv[1]
    inicio = C.q_de_raw(P.PLAY)
    q, previo, ev, fuera = [inicio[None]], inicio, [], []
    largo = lambda: sum(len(t) for t in q)
    mapa = None
    if modo == "verificar":
        mapa = json.loads((C.AQUI / "mapa.json").read_text())
    mitad = "mitad" in sys.argv                                   # solo las casillas de un color
    for nombre in espiral():
        if mitad and ("abcdefgh".index(nombre[0]) + int(nombre[1])) % 2 == 0:
            continue
        x, y = xy(nombre)
        if modo == "mirar":
            opciones = []
            for alto in (55.0, 70.0, 85.0):
                qa, ok, incl = postura(x, y, alto)
                if ok:
                    opciones.append((min(cruces(qa), 8), -alto, cruces(qa), alto, qa, incl))
            if not opciones or max(o[2] for o in opciones) < 4:      # mirar desde mas alto o inclinando la herramienta
                for alto in (55.0, 70.0, 85.0, 100.0, 115.0):
                    for t in (-30, -20, -10, 10, 20, 30, 40):
                        qa, ok, incl = postura(x, y, alto, inclinaciones=(t,))
                        if ok:
                            opciones.append((min(cruces(qa), 8), -alto, cruces(qa), alto, qa, incl))
            if not opciones:
                fuera.append((nombre, "no se alcanza"))
                continue
            if max(o[2] for o in opciones) < 4:                       # se visita igual; su correccion saldra de las vecinas
                print(f"{nombre}: solo {max(o[2] for o in opciones)} cruces a la vista, no se podra medir")
            _, _, n, alto, qa, incl = max(opciones, key=lambda o: o[:2])
            q.append(P.tramo(previo, qa))
            ev.append(dict(casilla=nombre, xy=[x, y], alto=alto, foto=largo() + 130, cruces=n, incl=incl))
            q.append(np.repeat(qa[None], 160, 0))
            previo = qa
        else:
            try:
                a, b, c = PM.tramos(x, y, BAJO=ALTO_V)
            except AssertionError:
                fuera.append((nombre, "sin columna vertical"))
                continue
            if abs(b[-1][4]) > np.radians(60):
                fuera.append((nombre, "giro de muneca"))
                continue
            base = np.array([1, x / 100, y / 100, (x / 100) ** 2, (x / 100) * (y / 100), (y / 100) ** 2])
            d_tab = -(base @ np.array(mapa["coef"]))                 # lo contrario del error medido
            d_tab[2] = np.clip(d_tab[2], -3, 3)
            d_tab *= min(1.0, 6.0 / max(np.linalg.norm(d_tab), 1e-9))
            dq = PM.jinv(b[-1]) @ (Tbt[:3, :3] @ d_tab)
            peso = lambda n_: (np.clip(np.linspace(0, 1, n_), 0, 1) ** 2 * (3 - 2 * np.clip(np.linspace(0, 1, n_), 0, 1)))[:, None]
            b2 = b + peso(len(b)) * dq
            c2 = c + peso(len(c))[::-1] * dq
            q.append(P.tramo(previo, a[0])); q.append(a); q.append(b2)
            ev.append(dict(casilla=nombre, xy=[x, y], alto=ALTO_V, foto=largo() + 130, puesto=d_tab.tolist()))
            q.append(np.repeat(b2[-1:], 160, 0)); q.append(c2)
            previo = c2[-1]
    q.append(P.tramo(previo, inicio)); q.append(np.repeat(inicio[None], 50, 0))
    q = np.vstack(q)
    inv = np.linalg.inv(Tbt)
    punta = np.array([(inv @ cal.tcp(v))[2, 3] for v in q[::8]])
    bajo = min(mas_bajo(v) for v in q[::12])
    vel = np.degrees(np.abs(np.diff(q, axis=0)).max()) * 100
    print(f"{len(ev)} casillas de 64 | {len(q) / 100 / 60:.1f} min | punta minima {punta.min():.1f} mm | mallas CAD minimo {bajo:.1f} mm | vel max {vel:.0f} deg/s | giro muneca max {np.degrees(np.abs(q[:, 4]).max()):.0f} deg")
    if fuera:
        print("fuera:", fuera)
    if modo == "mirar":
        print("alturas:", {int(h): sum(1 for e in ev if e["alto"] == h) for h in sorted({e["alto"] for e in ev})}, "| cruces visibles: min", min(e["cruces"] for e in ev), "| inclinacion", round(min(e["incl"] for e in ev)), "a", round(max(e["incl"] for e in ev)), "deg")
    assert bajo > 2 and vel < 60 and punta.min() > (45 if modo == "mirar" else ALTO_V - 2)
    np.savez(C.AQUI / ("ref_espiral.npz" if modo == "mirar" else "ref_verifica.npz"), q=q, play_raw=P.PLAY, eventos=json.dumps(ev), R_tablero=Tbt[:3, :3])


if __name__ == "__main__":
    main()
