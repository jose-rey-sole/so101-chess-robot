#!/usr/bin/env python3
"""Croquis (vista desde ARRIBA) del tablero RECORTADO (sin margenes blancos) acotado respecto a los BORDES DE LA MESA (60 x 50 cm). Salida: reports/tablero_chillon/croquis_mesa.png
Marco del modelo: la mesa ('tablon') va de x=-300 a 300 mm y de y=-95.6 (borde TRASERO, detras del robot) a 404.4 (borde DELANTERO, lado del jugador). Tablero: casilla 33 x 28 mm, centro en (0, 225)."""
from PIL import Image, ImageDraw, ImageFont
SC = 1.35; W, H = 1250, 1080; CX = 470; YB = 905
YT0, YT1 = -95.6, 404.4
def P(x, y): return (CX + x * SC, YB - (y - YT0) * SC)
im = Image.new("RGB", (W, H), (245, 245, 240)); d = ImageDraw.Draw(im)
F = lambda s, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)
def txt(xy, s, fill, size=15, bold=True):
    f = F(size, bold); bb = d.textbbox(xy, s, font=f); d.rectangle([bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2], fill=(222, 196, 150)); d.text(xy, s, fill=fill, font=f)
AM, VI = (255, 224, 0), (192, 60, 255)
d.rectangle([P(-300, YT1)[0], P(0, YT1)[1], P(300, YT0)[0], P(0, YT0)[1]], fill=(222, 196, 150), outline=(110, 80, 40), width=4)             # MESA 60 x 50
txt((P(-110, YT1 - 4)[0], P(0, YT1 - 4)[1] - 2), "BORDE DELANTERO de la mesa (tu lado)", (30, 100, 30), 14)
files = "hgfedcba"
def bloque(rangos, y0, fantasma=False):
    for fila, rango in enumerate(rangos):
        for k, f in enumerate(files):
            fi = "abcdefgh".index(f); osc = ((fi + rango - 1) % 2 == 0); xa = -132 + k * 33; ya = y0 + fila * 28
            a, b = (P(xa, ya + 28)[0], P(0, ya + 28)[1]), (P(xa + 33, ya)[0], P(0, ya)[1])
            if fantasma: d.rectangle([a, b], fill=(235, 215, 245) if osc else (255, 245, 200), outline=(150, 150, 150))
            else: d.rectangle([a, b], fill=VI if osc else AM, outline=(0, 0, 0))
        txt((P(137, y0 + fila * 28 + 20)[0], P(0, y0 + fila * 28 + 20)[1]), str(rango), (110, 110, 110) if fantasma else (0, 0, 0), 15)
bloque((4, 3, 2, 1), 225, True)                                                                                                            # hoja 2 recortada (rangos 4 a 1): fantasma
bloque((8, 7, 6, 5), 113)                                                                                                                  # hoja 1 recortada (rangos 8 a 5)
for k, f in enumerate(files): d.text((P(-132 + k * 33 + 16, 113)[0] - 4, P(0, 113)[1] + 4), f, fill=(0, 0, 0), font=F(15, True))
txt((P(-80, 281)[0], P(0, 281)[1] - 8), "HOJA 2 despues (rangos 4 a 1)", (120, 90, 140), 14)
# robot
d.rectangle([P(-55.5, 25.8)[0], P(0, 25.8)[1], P(55.5, -69.9)[0], P(0, -69.9)[1]], fill=(160, 165, 175), outline=(60, 60, 70), width=3)
cx, cy = P(0, 0); d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(230, 80, 60), outline=(120, 30, 20), width=3)
txt((cx + 18, cy - 9), "eje de giro", (170, 30, 20), 13); txt((P(-42, -50)[0], P(0, -50)[1]), "BASE DEL ROBOT", (40, 40, 50), 13)
d.line([P(0, 30), P(0, 46)], fill=(40, 40, 50), width=4); d.polygon([P(0, 55), P(-7, 42), P(7, 42)], fill=(40, 40, 50)); d.line([P(0, 56), P(0, 225)], fill=(230, 80, 60), width=2)
txt((P(-300, YT0 + 18)[0] + 6, P(0, YT0 + 18)[1] - 9), "BORDE TRASERO de la mesa (detras del robot)", (90, 60, 20), 14)
# cotas desde el borde TRASERO (derecha, fuera del tablero)
def cota(y, texto, color, dx):
    xx = 150 + dx; d.line([P(xx, YT0), P(xx, y)], fill=color, width=3); d.line([P(xx - 7, y), P(xx + 7, y)], fill=color, width=3); d.line([P(xx, y), P(132, y)], fill=color, width=1)
    txt((P(xx + 8, y)[0] + 6, P(0, y)[1] - 9), texto, color, 15)
d.line([P(55, YT0), P(150 + 84, YT0)], fill=(90, 90, 90), width=1)
cota(113, "20.9 cm del borde trasero: BORDE CERCANO del tablero (rango 8)", (0, 130, 60), 0)
cota(225, "32.1 cm del borde trasero: union hoja 1 / hoja 2", (130, 0, 130), 28)
cota(337, "43.3 cm del borde trasero: borde lejano (rango 1)", (200, 60, 0), 56)
# margenes laterales
ym = 169
d.line([P(-300, ym), P(-132, ym)], fill=(0, 0, 0), width=3); d.line([P(132, ym), P(300, ym)], fill=(0, 0, 0), width=3)
for xx in (-300, -132, 132, 300): d.line([P(xx, ym - 5), P(xx, ym + 5)], fill=(0, 0, 0), width=3)
txt((P(-250, ym)[0], P(0, ym)[1] - 26), "16.8 cm", (0, 0, 0), 15); txt((P(190, ym)[0], P(0, ym)[1] - 26), "16.8 cm", (0, 0, 0), 15)
txt((P(-110, 90)[0], P(0, 90)[1] - 8), "tablero de 26.4 cm de ancho, CENTRADO en la mesa", (0, 0, 0), 14)
# comprobacion
for k, s in enumerate(("COMPRUEBA que el modelo coincide con tu mesa: del borde trasero de la BASE del robot al borde trasero de la MESA debe haber ~2.6 cm,",
                       "y el eje del robot a 30 cm del borde izquierdo y a 30 cm del derecho (robot centrado en la mesa de 60 cm).",
                       "Si no coincide, dime las medidas reales y recalculo las cotas. HOJA 2: recorta tambien los margenes Y quita su fila de arriba (rango 5, repetida);")):
    txt((14, 940 + 26 * k), s, (170, 30, 20) if k < 2 else (60, 60, 60), 14, k < 2)
txt((14, 1018), "pegala borde con borde justo DEBAJO (mas lejos del robot) de la hoja 1, con cinta por detras.", (60, 60, 60), 14, False)
d.text((14, 10), "VISTA DESDE ARRIBA: tablero recortado respecto a los BORDES DE LA MESA (60 x 50 cm)", fill=(0, 0, 0), font=F(21, True))
d.text((14, 40), "Mide desde el borde trasero de la mesa (detras del robot). Columna a a la DERECHA y h a la IZQUIERDA, vista desde el robot.", fill=(60, 60, 60), font=F(14))
im.save("reports/tablero_chillon/croquis_mesa.png"); print("ok", im.size)
