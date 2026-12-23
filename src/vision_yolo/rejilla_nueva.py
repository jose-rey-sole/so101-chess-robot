#!/usr/bin/env python3
"""Rejilla (7x7 esquinas interiores) del tablero VACIO en una vista nueva de la camara fija, buscando en TODA la imagen (jugar.rejilla necesita una rejilla previa cercana).
Guarda el .npy en el formato del proyecto (fila 0 = arriba, columna 0 = izquierda) SIN tocar reports/phase5_handeye.  python vision_yolo/rejilla_nueva.py foto.jpg salida.npy [overlay.jpg]"""
import sys, cv2, numpy as np
img = cv2.imread(sys.argv[1]); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
claro = cv2.GaussianBlur((((hsv[..., 0] > 20) & (hsv[..., 0] < 65) & (hsv[..., 1] > 60)) * 255).astype(np.uint8), (0, 0), 1.5)
gris = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.5); L = None
for nombre, mapa in (("mascara amarilla", claro), ("gris", gris)):
    for flags in (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY, cv2.CALIB_CB_EXHAUSTIVE):
        ok, c = cv2.findChessboardCornersSB(mapa, (7, 7), flags)
        if ok:
            Q = c.reshape(7, 7, 2)
            if Q[0, 0, 1] > Q[6, 0, 1]: Q = Q[::-1]
            if Q[0, 0, 0] > Q[0, 6, 0]: Q = Q[:, ::-1]
            L = np.ascontiguousarray(Q).astype(np.float32); print("esquinas encontradas con", nombre); break
    if L is not None: break
if L is None: raise SystemExit("NO se encontraron las 49 esquinas")
np.save(sys.argv[2], L); lado = np.linalg.norm(np.diff(L, axis=1), axis=2)
print("paso horizontal medio (px) por fila:", np.round(lado.mean(1), 1), "| esquina 0,0:", L[0, 0].round(0), "| esquina 6,6:", L[6, 6].round(0))
if len(sys.argv) > 3:
    v = img.copy()
    for i in range(7):
        for j in range(7): cv2.circle(v, tuple(int(x) for x in L[i, j]), 7, (0, 0, 255), -1); cv2.putText(v, f"{i}{j}", tuple(int(x) + 8 for x in L[i, j]), 0, 0.5, (255, 255, 255), 1)
    cv2.imwrite(sys.argv[3], v)
