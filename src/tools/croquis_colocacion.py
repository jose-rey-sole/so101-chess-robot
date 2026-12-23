#!/usr/bin/env python3
"""Croquis (vista desde ARRIBA) de donde colocar la hoja 1 del tablero respecto al robot. Salida: reports/tablero_chillon/croquis_colocacion.png"""
from PIL import Image, ImageDraw, ImageFont
SC = 1.7; W, H = 1400, 1000; CX = 560; YB = 930                       # CX: px del eje x=0; YB: px del y=-90 mm (parte baja)
def P(x, y): return (CX + x * SC, YB - (y + 90) * SC)                  # x derecha (+X), y hacia ADELANTE (arriba en el dibujo)
im = Image.new("RGB", (W, H), (245, 245, 240)); d = ImageDraw.Draw(im)
F = lambda s, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)
AM, VI = (255, 224, 0), (192, 60, 255)
def txt(xy, s, fill, size=15, bold=True, bg=True):
    f = F(size, bold); bb = d.textbbox(xy, s, font=f)
    if bg: d.rectangle([bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2], fill=(245, 245, 240))
    d.text(xy, s, fill=fill, font=f)
d.rectangle([P(-260, 390)[0], P(0, 390)[1], P(260, 390)[0], P(0, -90)[1]], fill=(232, 224, 205), outline=(190, 180, 160))     # mesa
# hoja A4 apaisada: 297 x 210, borde superior (el mas cercano al robot) a 64 mm del eje
y1, y2 = 64, 64 + 210
d.rectangle([P(-148.5, y2)[0], P(0, y2)[1], P(148.5, y1)[0], P(0, y1)[1]], fill=(255, 255, 255), outline=(110, 110, 110), width=3)
files = "hgfedcba"
for fila, rango in enumerate((8, 7, 6, 5)):                              # rango 8 pegado al borde cercano al robot
    for k, f in enumerate(files):
        fi = "abcdefgh".index(f); oscura = ((fi + rango - 1) % 2 == 0); xa = -132 + k * 33; ya = 113 + fila * 28
        d.rectangle([P(xa, ya + 28)[0], P(0, ya + 28)[1], P(xa + 33, ya)[0], P(0, ya)[1]], fill=VI if oscura else AM, outline=(0, 0, 0))
    txt((P(137, 113 + fila * 28 + 20)[0], P(0, 113 + fila * 28 + 20)[1]), str(rango), (0, 0, 0), 18)
for k, f in enumerate(files): txt((P(-132 + k * 33 + 16, 113)[0] - 4, P(0, 113)[1] + 5), f, (0, 0, 0), 16, bg=False)
# hoja 2 (punteada)
for yy in (225, 337):
    for xx in range(-132, 132, 12): d.line([P(xx, yy), P(xx + 6, yy)], fill=(140, 140, 140), width=2)
txt((P(-72, 300)[0], P(0, 300)[1]), "aqui ira la hoja 2 (rangos 5 a 1)", (110, 110, 110), 15, False)
# robot
d.rectangle([P(-55.5, 25.8)[0], P(0, 25.8)[1], P(55.5, -69.9)[0], P(0, -69.9)[1]], fill=(160, 165, 175), outline=(60, 60, 70), width=3)
cx, cy = P(0, 0); d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(230, 80, 60), outline=(120, 30, 20), width=3)
txt((cx + 22, cy - 10), "EJE DE GIRO (0 mm)", (170, 30, 20), 15)
txt((P(-45, -48)[0], P(0, -48)[1]), "BASE DEL ROBOT", (40, 40, 50), 15)
d.line([P(0, 30), P(0, 50)], fill=(40, 40, 50), width=4); d.polygon([P(0, 60), P(-7, 46), P(7, 46)], fill=(40, 40, 50)); txt((P(10, 52)[0], P(0, 52)[1]), "frente del robot", (40, 40, 50), 14, False)
# linea central
d.line([P(0, 0), P(0, 232)], fill=(230, 80, 60), width=2)
# cotas a la izquierda (fuera del papel)
def cota(y, texto, color, dx):
    xx = 185 + dx; d.line([P(xx, 0), P(xx, y)], fill=color, width=3); d.line([P(xx - 7, y), P(xx + 7, y)], fill=color, width=3); d.line([P(xx, y), P(148.5 if y >= 64 else 56, y)], fill=color, width=1)
    txt((P(xx + 8, y)[0] + 6, P(0, y)[1] - 9), texto, color, 15)
d.line([P(56, 0), P(185 + 84, 0)], fill=(90, 90, 90), width=1)
cota(113, "113 mm: borde de COLOR (rango 8)", (0, 130, 60), 0)
cota(64, "64 mm: borde del PAPEL", (210, 100, 0), 28)
cota(225, "225 mm: centro del tablero", (130, 0, 130), 56)
cota(26, "26 mm: borde delantero de la base", (0, 90, 200), 84)
d.line([P(-132, 247), P(132, 247)], fill=(0, 0, 0), width=3); d.line([P(-132, 241), P(-132, 253)], fill=(0, 0, 0), width=3); d.line([P(132, 241), P(132, 253)], fill=(0, 0, 0), width=3)
txt((P(-92, 262)[0], P(0, 262)[1]), "264 mm de color: 132 mm a cada lado del eje", (0, 0, 0), 15)
txt((P(-120, 378)[0], P(0, 378)[1]), "TU (jugador humano) estas de ESTE lado", (30, 100, 30), 17)
d.text((14, 12), "VISTA DESDE ARRIBA: donde pegar la HOJA 1 (rangos 8 a 5)", fill=(0, 0, 0), font=F(22, True))
d.text((14, 44), "El borde de color del rango 8 va a 113 mm del eje; el centro de la hoja, alineado con la linea roja (eje del robot).", fill=(60, 60, 60), font=F(15))
d.text((14, 66), "Vista desde el robot hacia delante: columna a a la DERECHA y h a la IZQUIERDA.", fill=(60, 60, 60), font=F(15))
im.save("reports/tablero_chillon/croquis_colocacion.png"); print("ok", im.size)
