#!/usr/bin/env python3
"""Regenera reports/phase5_handeye/lattice_fija_px.npy (7x7x2: esquinas interiores, fila 0 = arriba/rango 8, columna 0 = izquierda/archivo a) a partir de las 4 esquinas EXTERIORES del tablero de papel
(tablero_papel_medido.json, de medir_tablero_color.py sobre el tablero vacio) con una homografia 8x8. Uso: ./py.sh camera_calib/lattice_desde_contorno.py"""
import json, numpy as np, cv2
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "reports/phase5_handeye"
C = np.array(json.load(open(R / "tablero_papel_medido.json"))["esquinas_px"], np.float32)               # sup-izq, sup-der, inf-der, inf-izq
H = cv2.getPerspectiveTransform(np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32), C)
g = np.array([[[c, r, 1.0] for c in range(1, 8)] for r in range(1, 8)]); P = (g @ H.T); P = (P[..., :2] / P[..., 2:]).astype(np.float64)
np.save(R / "lattice_fija_px.npy", P); print("lattice guardada", P.shape, "esquina central", P[3, 3].round(1))
