#!/usr/bin/env python3
"""Tablero de colores chillones en UNA sola hoja (A3 apaisado 420x297 mm, o tamano ajustado al tablero + margen) para imprimir en gigantografia a ESCALA REAL.
Mismo diseno que el de 2 hojas A4: casillas 33 (ancho, columnas) x 28 mm (alto, rangos); claras = AMARILLO, oscuras = VIOLETA (a1 oscura); rango 8 ARRIBA (junto al robot), columna a a la IZQUIERDA.
Lleva regla de verificacion (barra de 100 mm y cuadro de 20 mm) y cruces de corte en las 4 esquinas del tablero. PDF con /PrintScaling /None.
  ./py.sh tools/generar_tablero_a3.py [--casilla_mm 28 --ancho_mm 33]"""
import argparse, zlib
from pathlib import Path
import numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument("--casilla_mm", type=float, default=28.0); ap.add_argument("--ancho_mm", type=float, default=33.0); ap.add_argument("--dpi", type=int, default=300); ap.add_argument("--margen_mm", type=float, default=10.0)
ap.add_argument("--salida", default=str(Path(__file__).resolve().parent.parent / "reports/tablero_chillon")); a = ap.parse_args()
px = a.dpi / 25.4; AMARILLO = (0, 224, 255); VIOLETA = (255, 60, 192); F = cv2.FONT_HERSHEY_SIMPLEX; BW, BH = 8 * a.ancho_mm, 8 * a.casilla_mm
def hoja(Wmm, Hmm, regla):
    W, H = int(round(Wmm * px)), int(round(Hmm * px)); im = np.full((H, W, 3), 255, np.uint8); x0 = (Wmm - BW) / 2.0 * px; y0 = (Hmm - BH) / 2.0 * px - (6 * px if regla else 0)
    for fila in range(8):                                        # fila 0 arriba = rango 8
        r = 8 - fila
        for f in range(8):
            oscura = ((f + (r - 1)) % 2 == 0)
            xa, ya = int(round(x0 + f * a.ancho_mm * px)), int(round(y0 + fila * a.casilla_mm * px)); xb, yb = int(round(x0 + (f + 1) * a.ancho_mm * px)), int(round(y0 + (fila + 1) * a.casilla_mm * px))
            im[ya:yb, xa:xb] = VIOLETA if oscura else AMARILLO
    x1, y1 = int(round(x0 + BW * px)), int(round(y0 + BH * px)); cv2.rectangle(im, (int(x0), int(y0)), (x1, y1), (0, 0, 0), max(2, int(0.35 * px)))
    for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):                                             # cruces de corte fuera de las esquinas
        L = int(5 * px); o = int(3 * px); sx = -1 if cx == x0 else 1; sy = -1 if cy == y0 else 1; qx, qy = int(cx + sx * o), int(cy + sy * o)
        cv2.line(im, (qx - L, qy), (qx + L, qy), (0, 0, 0), 2); cv2.line(im, (qx, qy - L), (qx, qy + L), (0, 0, 0), 2)
    if regla:
        yb = int(y1 + 14 * px); xb = int(x0); cv2.line(im, (xb, yb), (xb + int(100 * px), yb), (0, 0, 0), 4)
        for k in range(11): cv2.line(im, (xb + int(k * 10 * px), yb - (int(4 * px) if k % 5 == 0 else int(2.5 * px))), (xb + int(k * 10 * px), yb + (int(4 * px) if k % 5 == 0 else int(2.5 * px))), (0, 0, 0), 3)
        cv2.putText(im, "REGLA: la barra mide 100 mm y el cuadro 20 x 20 mm", (xb + int(108 * px), yb - int(2 * px)), F, 0.8 * px / 11.8, (0, 0, 0), 2); cv2.rectangle(im, (x1 - int(20 * px), yb - int(10 * px)), (x1, yb + int(10 * px)), (0, 0, 0), 3)
        cv2.putText(im, f"Tablero {BW:g} x {BH:g} mm | casilla {a.ancho_mm:g} x {a.casilla_mm:g} mm | imprimir al 100 % (tamano real) | rango 8 ARRIBA, a1 violeta", (xb, yb + int(11 * px)), F, 0.75 * px / 11.8, (0, 0, 0), 2)
    return im
def pdf(im, Wmm, Hmm, ruta):
    wp, hp = Wmm / 25.4 * 72, Hmm / 25.4 * 72; h, w = im.shape[:2]; z = zlib.compress(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).tobytes(), 9); c = f"q {wp:.2f} 0 0 {hp:.2f} 0 0 cm /Im0 Do Q".encode()
    objs = {1: b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>", 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            3: f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wp:.2f} {hp:.2f}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>".encode(),
            4: f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(z)} >>\nstream\n".encode() + z + b"\nendstream",
            5: f"<< /Length {len(c)} >>\nstream\n".encode() + c + b"\nendstream"}
    o = bytearray(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n"); offs = {}
    for n in sorted(objs): offs[n] = len(o); o += f"{n} 0 obj\n".encode() + objs[n] + b"\nendobj\n"
    xr = len(o); o += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(f"{offs[n]:010d} 00000 n \n".encode() for n in sorted(objs)) + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xr}\n%%EOF\n".encode(); Path(ruta).write_bytes(bytes(o))
out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
im3 = hoja(420, 297, True); pdf(im3, 420, 297, out / "tablero_chillon_A3.pdf"); cv2.imwrite(str(out / "tablero_chillon_A3_vista.png"), cv2.resize(im3, (im3.shape[1] // 4, im3.shape[0] // 4)))
Wa, Ha = BW + 2 * a.margen_mm, BH + 2 * a.margen_mm + 22; ima = hoja(Wa, Ha, True); pdf(ima, Wa, Ha, out / f"tablero_chillon_ajustado_{Wa:.0f}x{Ha:.0f}mm.pdf")
print("A3 420x297 mm:", out / "tablero_chillon_A3.pdf"); print(f"ajustado {Wa:.0f}x{Ha:.0f} mm:", out / f"tablero_chillon_ajustado_{Wa:.0f}x{Ha:.0f}mm.pdf")
