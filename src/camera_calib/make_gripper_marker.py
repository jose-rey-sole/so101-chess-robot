#!/usr/bin/env python3
"""Genera una hoja A4 (PNG a 304.8 dpi) con marcadores ArUco DICT_4X4_50 para pegar en el gripper.
Cuadrado NEGRO de 25.0 mm exactos (6 celdas de 4.1667 mm) con 4 mm de margen BLANCO alrededor, igual que las placas del CAD.
  python make_gripper_marker.py [--ids 10 11] -> aruco_gripper_ids_10_11_A4.png
IMPRIME AL 100 % (sin 'ajustar a la pagina') y VERIFICA con regla que el cuadrado negro mide 25 mm."""
import argparse, sys
import numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument("--ids", type=int, nargs="+", default=[10, 11]); ap.add_argument("--out", default=None)
a = ap.parse_args()
CELL, MARGIN = 50, 48            # px; a 304.8 dpi: 300 px = 25.0 mm y 48 px = 4.0 mm
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
W, H = 2520, 3500                # A4 a 304.8 dpi
page = np.full((H, W), 255, np.uint8)
for k, i in enumerate(a.ids):
    m = cv2.aruco.generateImageMarker(d, i, 6 * CELL)                    # 300 px con borde negro de 1 celda
    s = 6 * CELL + 2 * MARGIN
    x0, y0 = 300 + (k % 3) * (s + 150), 300 + (k // 3) * (s + 150)
    page[y0 + MARGIN:y0 + MARGIN + 300, x0 + MARGIN:x0 + MARGIN + 300] = m
    cv2.rectangle(page, (x0, y0), (x0 + s, y0 + s), 160, 2)               # linea de corte tenue
    cv2.putText(page, f"id {i}", (x0, y0 + s + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
cv2.putText(page, "ArUco DICT_4X4_50 | cuadrado negro = 25.0 mm | imprimir al 100 % y medir", (300, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 3)
out = a.out or f"aruco_gripper_ids_{'_'.join(map(str, a.ids))}_A4.png"
import struct, zlib
cv2.imwrite(out, page)
raw = open(out, "rb").read()                       # inserta el chunk pHYs: 12000 px/m = 304.8 dpi (PIL no hace falta)
chunk = b"pHYs" + struct.pack(">IIB", 12000, 12000, 1)
phys = struct.pack(">I", 9) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xffffffff)
pos = 8 + 4 + 4 + 13 + 4                           # firma + (len,tipo,IHDR 13 bytes,crc)
open(out, "wb").write(raw[:pos] + phys + raw[pos:])
print("guardado con dpi 304.8 (cuadrado negro = 25.0 mm al imprimir al 100 %):", out)
