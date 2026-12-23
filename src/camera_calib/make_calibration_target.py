#!/usr/bin/env python3
"""Genera la hoja A4 del patron ChArUco (6x8 casillas de 30.0 mm, marcadores de 22 mm, DICT_5X5_100) a 304.8 dpi.
  python camera_calib/make_calibration_target.py
IMPRIME AL 100 % (sin 'ajustar a la pagina'), PEGA sobre una superficie RIGIDA y PLANA (carton grueso, tablero) y mide con regla que
el cuadrado mide 30.0 mm: esa medida entra en la calibracion. Si tu impresion mide otra cosa, indicalo con --square en la calibracion."""
import struct, zlib
from pathlib import Path
import numpy as np, cv2
import argparse
import calibrate_intrinsics as ci
ap = argparse.ArgumentParser(); ap.add_argument("--cols", type=int, default=ci.COLS); ap.add_argument("--rows", type=int, default=ci.ROWS)
ap.add_argument("--square", type=float, default=ci.SQUARE_M); ap.add_argument("--marker", type=float, default=ci.MARKER_M); ap.add_argument("--out", default=None)
_a = ap.parse_args(); ci.COLS, ci.ROWS, ci.SQUARE_M, ci.MARKER_M = _a.cols, _a.rows, _a.square, _a.marker
make_board, COLS, ROWS, SQUARE_M = ci.make_board, ci.COLS, ci.ROWS, ci.SQUARE_M

PXMM = 12.0                              # 304.8 dpi -> 12 px/mm
board = make_board()
w, h = int(COLS * SQUARE_M * 1000 * PXMM), int(ROWS * SQUARE_M * 1000 * PXMM)
img = board.generateImage((w, h), marginSize=0, borderBits=1)
page = np.full((3500, 2520), 255, np.uint8)
x0, y0 = (2520 - w) // 2, 330
page[y0:y0 + h, x0:x0 + w] = img
cv2.rectangle(page, (x0 - 3, y0 - 3), (x0 + w + 3, y0 + h + 3), 0, 3)
cv2.putText(page, f"ChArUco {COLS}x{ROWS} | cuadrado = {SQUARE_M*1000:.1f} mm | DICT_5X5_100 | imprimir al 100 % y medir", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 3)
out = Path(__file__).resolve().parent / (_a.out or f"charuco_{COLS}x{ROWS}_{SQUARE_M*1000:.0f}mm_A4.png")
cv2.imwrite(str(out), page)
raw = out.read_bytes(); chunk = b"pHYs" + struct.pack(">IIB", 12000, 12000, 1)       # 304.8 dpi
phys = struct.pack(">I", 9) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xffffffff); pos = 8 + 4 + 4 + 13 + 4
out.write_bytes(raw[:pos] + phys + raw[pos:])
print("guardado:", out, f"| tamano del patron {w/PXMM:.0f} x {h/PXMM:.0f} mm (cabe en A4)")
