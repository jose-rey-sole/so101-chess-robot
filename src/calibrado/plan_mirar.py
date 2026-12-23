#!/usr/bin/env python3
"""5 cruces del tablero, dos vueltas (sin y con correccion por camara). Se detiene a 55 mm a mirar y baja a 29 mm.
NO toca el robot. Escribe ref_mirar.npz."""
import json

import numpy as np

import comun as C
import modelo_cal as M
import plan_peon as P

MIRAR, BAJO, ALTO, HZ = 55.0, 29.0, P.SOBRE, 100
cal, Tbt, (SX, SY) = P.cal, P.Tbt, json.loads((C.AQUI / "tablero.json").read_text())["casilla"]
CRUCES = {n: ((i - 3) * SX, (j - 3) * SY) for n, i, j in (("cerca-izq", 1, 1), ("cerca-der", 5, 1), ("centro", 3, 3), ("lejos-der", 5, 5), ("lejos-izq", 1, 5))}
s5 = lambda u: 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


def tramos(x, y, BAJO=BAJO):
    """Posturas de la columna (ALTO->MIRAR, MIRAR->BAJO), continuas en inclinacion."""
    abajo, t0 = P.columna(x, y, BAJO, ALTO, seg=4.0)                 # IK densa de arriba abajo, 400 muestras
    u = np.linspace(0, 1, len(abajo))
    alturas = BAJO + (ALTO - BAJO) * s5(u)
    h = alturas[::-1]                                               # abajo[0] es ALTO

    def entre(a, b, seg):
        hh = a + (b - a) * s5(np.linspace(0, 1, int(seg * HZ)))
        return np.array([np.interp(hh, h[::-1], abajo[::-1, j]) for j in range(5)]).T

    # bajada rapida: en el barrido del 8-dic tembló algo menos (0,56 vs 0,66 mm) y es mas agil
    return entre(ALTO, MIRAR, 0.9), entre(MIRAR, BAJO, 1.1), entre(BAJO, ALTO, 2.2)


def jinv(q):
    """Cuanto mover cada junta para desplazar la punta 1 mm en cada eje de la base (5x3)."""
    p0 = cal.tcp(q)[:3, 3]
    J = np.array([(cal.tcp(q + dq)[:3, 3] - p0) / 1e-4 for dq in np.eye(5) * 1e-4]).T
    return J.T @ np.linalg.inv(J @ J.T + 4.0 * np.eye(3))


def main():
    inicio = C.q_de_raw(P.PLAY)
    q, previo, ev = [inicio[None]], inicio, []
    largo = lambda: sum(len(t) for t in q)
    columnas = {n: tramos(*xy) for n, xy in CRUCES.items()}
    for corregir in (False, True):
        for nombre in CRUCES:
            a, b, c = columnas[nombre]
            q.append(P.tramo(previo, a[0])); q.append(a)
            k_foto = largo() + 100
            q.append(np.repeat(a[-1:], 250, 0))
            k_aplicar = largo()
            q.append(b)
            k_medir = largo() + 450
            q.append(np.repeat(b[-1:], 600, 0))
            q.append(c)
            Ji = jinv(b[-1])
            prueba = np.array([3.0, -2.0, 1.0])
            movido = cal.tcp(b[-1] + Ji @ prueba)[:3, 3] - cal.tcp(b[-1])[:3, 3]
            assert np.linalg.norm(movido - prueba) < 0.3, (nombre, movido)
            ev.append(dict(nombre=nombre, corregir=corregir, foto=k_foto, aplicar=k_aplicar, medir=k_medir, fin=largo(), jinv=Ji.tolist(), xy=CRUCES[nombre]))
            previo = c[-1]
    q.append(P.tramo(previo, inicio)); q.append(np.repeat(inicio[None], 50, 0))
    q = np.vstack(q)
    vel = np.degrees(np.abs(np.diff(q, axis=0)).max()) * HZ
    inv = np.linalg.inv(Tbt)
    h = np.array([(inv @ cal.tcp(x))[2, 3] for x in q[::10]])
    print(f"ref_mirar: {len(q) / HZ:.0f} s | punta minima {h.min():.1f} mm | velocidad max {vel:.0f} deg/s | la correccion mueve la punta lo pedido (<0,3 mm)")
    assert h.min() > BAJO - 0.5 and vel < 60
    np.savez(C.AQUI / "ref_mirar.npz", q=q, play_raw=P.PLAY, eventos=json.dumps(ev), R_tablero=Tbt[:3, :3], alto=BAJO)


if __name__ == "__main__":
    main()
