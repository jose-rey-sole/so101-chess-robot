#!/usr/bin/env python3
"""Tablero chillon 264x224 mm en UNA hoja A3 (420x297 mm, apaisada) CON FIDUCIALES en los margenes para calibrar en sitio:
  - 2 tiras ChArUco laterales (2 columnas x 13 filas, casilla 17 mm, marcador 12.5 mm) pegadas al tablero a 5 mm de sus bordes izquierdo y derecho: ids 0-12 (izq.) y 13-25 (der.)
  - 2 filas de 7 ArUco de 24 mm (ids 26-32 arriba, 33-39 abajo), DICT_4X4_50
Marco 'tablero': origen en la esquina superior-izquierda del tablero (esquina de a8 vista desde la camara fija), x a la derecha (a->h), y hacia abajo (rango 8 -> 1), mm. Guarda reports/tablero_chillon/fiduciales_a3.json
con las 4 esquinas de cada marcador en ese marco. A la camara de muneca (ve ~110-170 mm) las tiras laterales quedan a la vista sobre las columnas a y h y las filas sobre los rangos 8 y 1.
  ./py.sh tools/generar_tablero_a3_fiduciales.py"""
import sys, json, zlib
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; out = ROOT / "reports/tablero_chillon"; out.mkdir(parents=True, exist_ok=True)
DPI = 300; px = DPI / 25.4; WM, HM = 420.0, 297.0; SX, SY = 33.0, 28.0; BW, BH = 8 * SX, 8 * SY; X0, Y0 = (WM - BW) / 2, (HM - BH) / 2
AM = (0, 224, 255); VI = (255, 60, 192); D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); F = cv2.FONT_HERSHEY_SIMPLEX
W, H = int(round(WM * px)), int(round(HM * px)); im = np.full((H, W, 3), 255, np.uint8); mm = lambda v: int(round(v * px))
for fila in range(8):
    r = 8 - fila
    for f in range(8):
        oscura = ((f + (r - 1)) % 2 == 0); xa, ya, xb, yb = mm(X0 + f * SX), mm(Y0 + fila * SY), mm(X0 + (f + 1) * SX), mm(Y0 + (fila + 1) * SY); im[ya:yb, xa:xb] = VI if oscura else AM
cv2.rectangle(im, (mm(X0), mm(Y0)), (mm(X0 + BW), mm(Y0 + BH)), (0, 0, 0), max(2, mm(0.35)))
markers = {}                                                                   # id -> 4 esquinas (TL,TR,BR,BL) en el marco del tablero (mm)
def pega(img_gray, x, y, w, h):                                                # x,y: esquina sup-izq en la hoja (mm)
    g = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR); im[mm(y):mm(y) + g.shape[0], mm(x):mm(x) + g.shape[1]] = g
SQ, MK, COLS, ROWS = 17.0, 12.5, 2, 13
for nombre, x_hoja, ids in (("izq", X0 - 5 - COLS * SQ, list(range(0, 13))), ("der", X0 + BW + 5, list(range(13, 26)))):
    y_hoja = Y0 + (BH - ROWS * SQ) / 2.0
    b = cv2.aruco.CharucoBoard((COLS, ROWS), SQ / 1000, MK / 1000, D, np.array(ids, dtype=np.int32)); g = b.generateImage((mm(COLS * SQ), mm(ROWS * SQ)), marginSize=0, borderBits=1); pega(g, x_hoja, y_hoja, 0, 0)
    cv2.rectangle(im, (mm(x_hoja), mm(y_hoja)), (mm(x_hoja + COLS * SQ), mm(y_hoja + ROWS * SQ)), (0, 0, 0), 2)
    for i, op in zip(b.getIds().ravel().tolist(), b.getObjPoints()):
        c = np.array(op).reshape(4, 3)[:, :2] * 1000.0; markers[int(i)] = (c + np.array([x_hoja - X0, y_hoja - Y0])).round(3).tolist()
    cv2.putText(im, f"ChArUco {nombre} 2x13 | casilla {SQ:g} mm | ids {ids[0]}-{ids[-1]}", (mm(x_hoja - 2), mm(y_hoja - 3)), F, 0.55 * px / 11.8, (0, 0, 0), 2)
AR = 24.0; gap = 6.0; n = 7; tot = n * AR + (n - 1) * gap; xs = X0 + (BW - tot) / 2
for fila_n, (yy, ids) in enumerate(((Y0 - 5 - AR, range(26, 33)), (Y0 + BH + 5, range(33, 40)))):
    for k, i in enumerate(ids):
        x = xs + k * (AR + gap); g = cv2.aruco.generateImageMarker(D, i, mm(AR), borderBits=1); pega(g, x, yy, 0, 0)
        markers[int(i)] = [[x - X0, yy - Y0], [x + AR - X0, yy - Y0], [x + AR - X0, yy + AR - Y0], [x - X0, yy + AR - Y0]]
# regla de verificacion (vertical, en el margen izquierdo): barra de 100 mm y cuadro de 20 mm
xr = 18.0; y1 = Y0 + 20; cv2.line(im, (mm(xr), mm(y1)), (mm(xr), mm(y1 + 100)), (0, 0, 0), 4)
for k in range(11): cv2.line(im, (mm(xr - (4 if k % 5 == 0 else 2.5)), mm(y1 + 10 * k)), (mm(xr + (4 if k % 5 == 0 else 2.5)), mm(y1 + 10 * k)), (0, 0, 0), 3)
cv2.putText(im, "REGLA:", (mm(xr + 6), mm(y1 + 40)), F, 0.7 * px / 11.8, (0, 0, 0), 2); cv2.putText(im, "100 mm", (mm(xr + 6), mm(y1 + 50)), F, 0.7 * px / 11.8, (0, 0, 0), 2)
cv2.rectangle(im, (mm(xr - 10), mm(y1 + 125)), (mm(xr + 10), mm(y1 + 145)), (0, 0, 0), 3); cv2.putText(im, "20x20 mm", (mm(xr - 12), mm(y1 + 156)), F, 0.6 * px / 11.8, (0, 0, 0), 2)
cv2.putText(im, f"Tablero {BW:g} x {BH:g} mm | casilla {SX:g} x {SY:g} | imprimir al 100 % (tamano real) | rango 8 ARRIBA, a1 violeta | NO RECORTAR: los marcadores son fiduciales", (mm(X0 - 60), mm(HM - 4)), F, 0.6 * px / 11.8, (0, 0, 0), 2)
cv2.imwrite(str(out / "tablero_A3_fiduciales_vista.png"), cv2.resize(im, (W // 4, H // 4)))
wp, hp = WM / 25.4 * 72, HM / 25.4 * 72; z = zlib.compress(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).tobytes(), 9); c = f"q {wp:.2f} 0 0 {hp:.2f} 0 0 cm /Im0 Do Q".encode()
objs = {1: b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>", 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", 3: f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wp:.2f} {hp:.2f}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>".encode(),
        4: f"<< /Type /XObject /Subtype /Image /Width {W} /Height {H} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(z)} >>\nstream\n".encode() + z + b"\nendstream", 5: f"<< /Length {len(c)} >>\nstream\n".encode() + c + b"\nendstream"}
o = bytearray(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n"); offs = {}
for k in sorted(objs): offs[k] = len(o); o += f"{k} 0 obj\n".encode() + objs[k] + b"\nendobj\n"
xr_ = len(o); o += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(f"{offs[k]:010d} 00000 n \n".encode() for k in sorted(objs)) + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xr_}\n%%EOF\n".encode(); (out / "tablero_A3_fiduciales.pdf").write_bytes(bytes(o))
json.dump(dict(nota="marco 'tablero': origen esquina sup-izq del tablero (a8), x->h, y hacia el rango 1, mm. Sin marcadores: casillas 33 x 28.", diccionario="DICT_4X4_50", hoja_mm=[WM, HM], tablero_mm=[BW, BH], tablero_origen_en_hoja_mm=[X0, Y0], casilla_mm=[SX, SY], marcadores=markers), open(out / "fiduciales_a3.json", "w"), indent=1)
g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); det = cv2.aruco.ArucoDetector(D, cv2.aruco.DetectorParameters()); c_, ids_, _ = det.detectMarkers(g); print("PDF:", out / "tablero_A3_fiduciales.pdf"); print(f"deteccion de prueba sobre la hoja renderizada: {0 if ids_ is None else len(ids_)} de {len(markers)} marcadores")
