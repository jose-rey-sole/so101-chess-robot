#!/usr/bin/env python3
"""Con las medidas de la espiral ajusta un mapa suave del error sobre el tablero (mapa.json). NO toca el robot.
  <venv del juego>/python mapa.py [carpeta]        construye el mapa
  <venv del juego>/python mapa.py verifica [carpeta]   resultado de la pasada de verificacion"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

import comun as C
import mirar as V

LETRAS = "abcdefgh"


def base(x, y, grado):
    x, y = np.asarray(x) / 100, np.asarray(y) / 100
    todo = [np.ones_like(x), x, y, x * x, x * y, y * y]
    return np.stack(todo[: {0: 1, 1: 3, 2: 6}[grado]], axis=-1)


def ajustar(X, y, E, grado):
    """minimos cuadrados con perdida de Huber (una medida mala no arrastra el mapa)"""
    A = base(X, y, grado)
    coef = np.linalg.lstsq(A, E, rcond=None)[0]
    for _ in range(15):
        r = np.linalg.norm(E - A @ coef, axis=1)
        w = np.sqrt(np.minimum(1.0, 1.0 / np.maximum(r, 1e-9)))[:, None]
        coef = np.linalg.lstsq(A * w, E * w, rcond=None)[0]
    return coef


def rejilla(valores, titulo):
    print(titulo)
    print("      " + "    ".join(LETRAS[::-1]))                 # vista desde detras del robot: h a la izquierda
    for fila in range(1, 9):                                  # arriba = fila 1 (la lejana)
        print(f"  {fila}  " + " ".join(f"{valores[f'{c}{fila}']:4.1f}" if f"{c}{fila}" in valores else "   -" for c in LETRAS[::-1]))


def main():
    verifica = len(sys.argv) > 1 and sys.argv[1] == "verifica"
    resto = sys.argv[2:] if verifica else sys.argv[1:]
    carpeta = Path(resto[0]) if resto else Path(sorted(glob.glob(str(C.AQUI / ("verifica_2*" if verifica else "espiral_2*"))))[-1])
    filas = [f for f in json.loads((carpeta / "informe.json").read_text()) if f["medida"].get("error_mm")]
    xy = np.array([f["xy"] for f in filas]); E = np.array([f["medida"]["error_mm"] for f in filas])
    if verifica:
        inv = np.linalg.inv(V.Tbt)
        dev = np.array([(inv @ V.cal.tcp(C.q_de_raw(f["q_raw"])))[:3, 3] + f["medida"]["error_mm"] - [*f["xy"], f["alto"]] for f in filas])
        h = np.linalg.norm(dev[:, :2], axis=1)
        print(f"VERIFICACION a {filas[0]['alto']:.0f} mm con el mapa, {len(filas)} casillas medidas: horizontal media {h.mean():.1f} mm, mediana {np.median(h):.1f}, p90 {np.percentile(h, 90):.1f}, peor {h.max():.1f} | altura media {dev[:, 2].mean():+.1f}, dispersion {dev[:, 2].std():.1f}")
        print(f"  sin el mapa habria sido (mismas casillas): {np.linalg.norm((dev - np.array([f['puesto'] for f in filas]))[:, :2], axis=1).mean():.1f} mm de media")
        rejilla({f["casilla"]: v for f, v in zip(filas, h)}, "\ndesvio horizontal por casilla (mm)")
        return
    n = len(filas)
    print(f"{n} casillas medidas | error sin mapa: horizontal media {np.linalg.norm(E[:, :2], axis=1).mean():.2f} mm (peor {np.linalg.norm(E[:, :2], axis=1).max():.1f}), altura media {E[:, 2].mean():+.2f}, dispersion {E[:, 2].std():.2f}")
    rejilla({f["casilla"]: np.hypot(*f["medida"]["error_mm"][:2]) for f in filas}, "\nerror horizontal medido por casilla (mm), visto desde detras del robot")
    print("\nque queda al corregir con cada mapa (cada casilla se predice SIN usarla):")
    res = {}
    for grado, nombre in ((0, "un solo desplazamiento"), (1, "plano"), (2, "superficie curva")):
        r = np.array([E[i] - base(*xy[i], grado) @ ajustar(*np.delete(xy, i, 0).T, np.delete(E, i, 0), grado) for i in range(n)])
        h = np.linalg.norm(r[:, :2], axis=1)
        res[grado] = h.mean()
        print(f"  {nombre:24s} horizontal media {h.mean():.2f}, p90 {np.percentile(h, 90):.2f}, peor {h.max():.2f} | altura dispersion {r[:, 2].std():.2f}")
    grado = 2 if res[2] < res[1] - 0.05 else (1 if res[1] < res[0] - 0.05 else 0)
    coef = np.zeros((6, 3)); c = ajustar(*xy.T, E, grado); coef[: len(c)] = c
    (C.AQUI / "mapa.json").write_text(json.dumps(dict(coef=coef.tolist(), grado=grado, casillas=n, sesion=carpeta.name), indent=1))
    print(f"\nmapa guardado (grado {grado})")


if __name__ == "__main__":
    main()
