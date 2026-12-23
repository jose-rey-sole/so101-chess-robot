"""Esquinas de las 64 casillas en la foto de la camara fija (segun la pose del tablero). Escribe cuadros_fija.json."""
import json

import cv2
import numpy as np

import comun as C
import plan_mover as M
import ver_peon as F

SX, SY = 33.0, 28.0
q = {}
for f in "abcdefgh":
    for r in range(1, 9):
        x, y = M.punto(f"{f}{r}")
        pts = np.array([[x - SX / 2, y - SY / 2, 0], [x + SX / 2, y - SY / 2, 0], [x + SX / 2, y + SY / 2, 0], [x - SX / 2, y + SY / 2, 0]], float)
        q[f"{f}{r}"] = cv2.projectPoints(pts, F.rv, F.tv, F.K, F.D)[0][:, 0].tolist()
(C.AQUI / "cuadros_fija.json").write_text(json.dumps(q))
print("cuadros guardados:", len(q))
