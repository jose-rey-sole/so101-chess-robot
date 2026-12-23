#!/usr/bin/env python3
"""Genera el tablero IMPRIMIBLE en 2 hojas A4 (apaisadas, 300 dpi) con colores chillones: casillas claras = AMARILLO, oscuras = VIOLETA/MAGENTA (a1 oscura, rango 8 ARRIBA = junto al robot, columna a a la IZQUIERDA vista desde la camara fija).
Hoja 1: rangos 8-5. Hoja 2: rangos 5-1 (el rango 5 se REPITE: se superpone sobre el de la hoja 1 y se pega con cinta). Marcas de registro en cruz. Imprimir al 100 % (sin 'ajustar a pagina') y comprobar con una regla.
  ./py.sh tools/generar_tablero_chillon.py --casilla_mm 27"""
import argparse, numpy as np, cv2
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--casilla_mm", type=float, default=27.0, help="alto de la casilla (en la direccion de los rangos, hacia/desde el robot)"); ap.add_argument("--ancho_mm", type=float, default=None, help="ancho de la casilla (direccion de las columnas, en X); por defecto = alto: casilla cuadrada"); ap.add_argument("--dpi", type=int, default=300); ap.add_argument("--hoja2_sin_repetir", action="store_true", help="genera SOLO la hoja 2 con los rangos 4-1 (sin el rango 5 repetido), para cuando la hoja 1 ya esta impresa y recortada"); ap.add_argument("--salida", default="reports/tablero_chillon"); a = ap.parse_args()
px = a.dpi / 25.4; S = a.casilla_mm * px; SX = (a.ancho_mm or a.casilla_mm) * px; W, H = int(297 * px), int(210 * px)
AMARILLO = (0, 224, 255); VIOLETA = (255, 60, 192)          # BGR: amarillo (255,224,0) y violeta-magenta (192,60,255)
x0 = (W - 8 * SX) / 2.0
def pagina(rangos, y0):
    im = np.full((H, W, 3), 255, np.uint8)
    for fila, r in enumerate(rangos):                        # fila 0 arriba
        for f in range(8):
            oscura = ((f + (r - 1)) % 2 == 0)               # a1 (f=0,r=1) oscura
            xa, ya = int(round(x0 + f * SX)), int(round(y0 + fila * S)); xb, yb = int(round(x0 + (f + 1) * SX)), int(round(y0 + (fila + 1) * S))
            im[ya:yb, xa:xb] = VIOLETA if oscura else AMARILLO
    n = len(rangos); x1, y1 = int(round(x0 + 8 * SX)), int(round(y0 + n * S))
    cv2.rectangle(im, (int(x0), int(y0)), (x1, y1), (0, 0, 0), max(2, int(0.35 * px)))                      # contorno negro fino
    for (cx, cy) in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):                                              # cruces de registro fuera de las esquinas
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)): pass
        L = int(6 * px); o = int(4 * px); sx = -1 if cx == x0 else 1; sy = -1 if cy == y0 else 1; px_, py_ = int(cx + sx * o), int(cy + sy * o)
        cv2.line(im, (px_ - L, py_), (px_ + L, py_), (0, 0, 0), 2); cv2.line(im, (px_, py_ - L), (px_, py_ + L), (0, 0, 0), 2)
    # REGLA DE CALIBRACION en el margen blanco de abajo: la barra debe medir 100 mm y el cuadro 50 x 50 mm al imprimir (si no, la impresion NO esta al 100 %)
    yb = int(H - 15 * px); xb = int(x0)
    cv2.line(im, (xb, yb), (xb + int(100 * px), yb), (0, 0, 0), 3)
    for k in range(11): cv2.line(im, (xb + int(k * 10 * px), yb - (int(5 * px) if k % 5 == 0 else int(3 * px))), (xb + int(k * 10 * px), yb + (int(5 * px) if k % 5 == 0 else int(3 * px))), (0, 0, 0), 2)
    cv2.putText(im, "REGLA: la barra debe medir 100 mm y el cuadro 20 x 20 mm", (xb + int(108 * px), yb - int(4 * px)), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * px / 11.8, (0, 0, 0), 2)
    cv2.rectangle(im, (xb + int(210 * px), int(H - 30 * px)), (xb + int(230 * px), int(H - 10 * px)), (0, 0, 0), 3)
    cv2.putText(im, f"Hoja {'1' if rangos[0] == 8 else '2'}  |  casilla {(a.ancho_mm or a.casilla_mm):g} x {a.casilla_mm:g} mm (ancho x alto)  |  imprimir al 100 %  |  " + ("pegar borde con borde justo debajo de la hoja 1 (mas lejos del robot)" if rangos[0] == 4 else "rango 5 repetido: superponer y pegar"), (int(10 * px), int(8 * px)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * px / 11.8, (60, 60, 60), 2)
    return im
import zlib
def escribir_pdf(paginas, ruta):
    """PDF A4 apaisado con la imagen a pagina completa y /PrintScaling /None (Adobe/Okular/Evince respetan 'tamano real'); sin Pillow"""
    objs = []; hdr = b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n"; kids = []; n = 3 + 0
    cuerpo = []                                                      # lista de (num, bytes)
    cuerpo.append((1, b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None /Duplex /Simplex >> >>"))
    for i, im in enumerate(paginas):
        pg, imn, ct = 3 + 3 * i, 4 + 3 * i, 5 + 3 * i; kids.append(f"{pg} 0 R")
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); z = zlib.compress(rgb.tobytes(), 9); h, w = im.shape[:2]
        cuerpo.append((pg, f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 841.89 595.28] /Resources << /XObject << /Im0 {imn} 0 R >> >> /Contents {ct} 0 R >>".encode()))
        cuerpo.append((imn, f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(z)} >>\nstream\n".encode() + z + b"\nendstream"))
        c = b"q 841.89 0 0 595.28 0 0 cm /Im0 Do Q"; cuerpo.append((ct, f"<< /Length {len(c)} >>\nstream\n".encode() + c + b"\nendstream"))
    cuerpo.append((2, f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(paginas)} >>".encode()))
    cuerpo.sort(key=lambda t: t[0]); out_b = bytearray(hdr); offs = {}
    for num, data in cuerpo: offs[num] = len(out_b); out_b += f"{num} 0 obj\n".encode() + data + b"\nendobj\n"
    xref = len(out_b); out_b += f"xref\n0 {len(cuerpo) + 1}\n0000000000 65535 f \n".encode()
    for num, _ in cuerpo: out_b += f"{offs[num]:010d} 00000 n \n".encode()
    out_b += f"trailer\n<< /Size {len(cuerpo) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(); open(ruta, "wb").write(bytes(out_b))
out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
if a.hoja2_sin_repetir:
    p = pagina([4, 3, 2, 1], (H - 4 * S) / 2.0); cv2.imwrite(str(out / "hoja2_solo_rangos_4-1.png"), p)
    escribir_pdf([p], out / "hoja2_solo_rangos_4-1_A4.pdf"); print("PDF:", out / "hoja2_solo_rangos_4-1_A4.pdf"); raise SystemExit(0)
p1 = pagina([8, 7, 6, 5], (H - 4 * S) / 2.0); p2 = pagina([5, 4, 3, 2, 1], (H - 5 * S) / 2.0)
cv2.imwrite(str(out / "hoja1_rangos_8-5.png"), p1); cv2.imwrite(str(out / "hoja2_rangos_5-1.png"), p2)
escribir_pdf([p1, p2], out / "tablero_chillon_2_hojas_A4.pdf"); print("PDF:", out / "tablero_chillon_2_hojas_A4.pdf")
prev = np.vstack([cv2.resize(p1, (W // 4, H // 4)), cv2.resize(p2, (W // 4, H // 4))]); cv2.imwrite(str(out / "vista_previa.png"), prev)
print(f"casilla {(a.ancho_mm or a.casilla_mm):g} (ancho) x {a.casilla_mm:g} (alto) mm -> tablero {8*(a.ancho_mm or a.casilla_mm):.0f} x {8*a.casilla_mm:.0f} mm | hoja 1: 4 rangos ({4*a.casilla_mm:.0f} mm de alto), hoja 2: 5 rangos ({5*a.casilla_mm:.0f} mm)")
