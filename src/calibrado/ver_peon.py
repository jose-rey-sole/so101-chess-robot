#!/usr/bin/env python3
"""Donde esta el peon segun la camara FIJA (independiente de la calibracion del robot). NO toca el robot.
  <venv del juego>/python ver_peon.py foto.jpg     compara con fija_tablero.jpg (tablero vacio) y usa sus 49 esquinas"""
import json
import sys

import cv2
import numpy as np

import comun as C

ALTO_CENTROIDE = 14.0                    # altura aprox. del centro visible del peon visto desde arriba (peon de 39 mm)
fs = cv2.FileStorage(str(C.PROY.parent / "calibration/intrinsics_global.yaml"), cv2.FILE_STORAGE_READ)
K, D = fs.getNode("K").mat(), fs.getNode("D").mat()
fija = json.loads((C.AQUI / "tablero_fija.json").read_text())
tab = json.loads((C.AQUI / "tablero.json").read_text())
SX, SY = tab["casilla"]
j, i = np.mgrid[0:7, 0:7]
OBJ = np.c_[(i.ravel() - 3) * SX, (j.ravel() - 3) * SY, np.zeros(49)]
_, rv, tv = cv2.solvePnP(OBJ, np.array(fija["esquinas_px"]), K, D)
Rm = cv2.Rodrigues(rv)[0]
OJO = (-Rm.T @ tv).ravel()                                    # camara en el marco del tablero
ARRIBA = np.sign(OJO[2])


def al_tablero(px, alto):
    n = cv2.undistortPoints(np.array(px, float).reshape(-1, 1, 2), K, D)[:, 0]
    d = np.c_[n, np.ones(len(n))] @ Rm
    t = (ARRIBA * alto - OJO[2]) / d[:, 2]
    return (OJO + d * t[:, None])[:, :2]


def peon(foto):
    """-> (x, y) mm respecto al centro del tablero, area en px; o None"""
    vacio = cv2.imread(str(C.AQUI / "fija_tablero.jpg")).astype(int)
    img = cv2.imread(str(foto)).astype(int)
    dif = (np.abs(img - vacio).sum(axis=2) > 60).astype(np.uint8)
    marco = cv2.projectPoints(np.array([[a * 4.3 * SX, b * 4.3 * SY, 0] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float), rv, tv, K, D)[0][:, 0]
    zona = np.zeros_like(dif); cv2.fillConvexPoly(zona, marco.astype(np.int32), 1)
    dif = cv2.morphologyEx(dif & zona, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    dif = cv2.morphologyEx(dif, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dif)
    manchas = [(st[k, cv2.CC_STAT_AREA], k) for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > 600]
    if not manchas:
        return None
    area, k = max(manchas)
    return al_tablero(cen[k], ALTO_CENTROIDE)[0], int(area), len(manchas)


def casilla_de(p):
    return int(np.floor(p[0] / SX + 4)) + 1, int(np.floor(p[1] / SY + 4)) + 1


if __name__ == "__main__":
    r = peon(sys.argv[1])
    if r is None:
        print("No veo ningun peon en el tablero.")
    else:
        p, area, n = r
        c, f = casilla_de(p)
        centro = np.array([(c - 4.5) * SX, (f - 4.5) * SY])
        print(f"peon en columna {c}, fila {f} | a ({p[0] - centro[0]:+.1f}, {p[1] - centro[1]:+.1f}) mm del centro de esa casilla | mancha {area} px, manchas {n}")
