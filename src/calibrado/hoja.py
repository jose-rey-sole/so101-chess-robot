#!/usr/bin/env python3
"""Genera la hoja de calibracion A4 apaisada (hoja.pdf) y sus coordenadas (hoja.json). Ejecutar: /usr/bin/python3 -I hoja.py
Coordenadas en mm desde el centro de la hoja: +x derecha, +y alejandose del robot."""
import json
from pathlib import Path

import cv2
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

AQUI = Path(__file__).resolve().parent
LADO = 20.0                                                     # marcador ArUco, mm
MARCAS = {0: (-132, 88), 1: (132, 88), 2: (132, -88), 3: (-132, -88)}
PUNTOS = {f"P{8 * f + c + 1:02d}": ((c - 3.5) * 30.0, (2 - f) * 32.0) for f in range(5) for c in range(8)}

pag = landscape(A4)
c = canvas.Canvas(str(AQUI / "hoja.pdf"), pagesize=pag)
c.translate(pag[0] / 2, pag[1] / 2)
c.scale(mm, mm)                                                 # desde aqui todo en mm

dic = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
for i, (x, y) in MARCAS.items():
    img = cv2.aruco.drawMarker(dic, i, 6)                       # 6x6 modulos (borde incluido)
    m = LADO / 6
    c.setFillGray(0)
    for fila in range(6):
        for col in range(6):
            if img[fila, col] == 0:
                c.rect(x - LADO / 2 + col * m, y + LADO / 2 - (fila + 1) * m, m + 0.01, m + 0.01, stroke=0, fill=1)

for nombre, (x, y) in PUNTOS.items():                           # dianas en gris claro: la tinta de color resalta
    c.setStrokeGray(0.65)
    c.setLineWidth(0.15)
    c.line(x - 7, y, x + 7, y)
    c.line(x, y - 7, x, y + 7)
    for r in (2.0, 4.0):
        c.circle(x, y, r, stroke=1, fill=0)
    c.setFillGray(0.55)
    c.setFont("Helvetica", 2.6)
    c.drawString(x + 4.5, y + 4.5, nombre)

c.setStrokeGray(0)
c.setFillGray(0)
c.setLineWidth(0.2)
c.line(-100, -86, 100, -86)                                     # control de escala horizontal: 200 mm
for x in (-100, 100):
    c.line(x, -89, x, -83)
c.line(-136, -60, -136, 60)                                     # control de escala vertical: 120 mm
for y in (-60, 60):
    c.line(-139, y, -133, y)
c.setFont("Helvetica", 3.2)
c.drawCentredString(0, -83.5, "control: 200,0 mm entre marcas")
c.drawCentredString(0, -97, "▼  ESTE BORDE HACIA LA BASE DEL ROBOT  ▼")
c.drawCentredString(0, 90, "Calibracion SO-101 - imprimir al 100 % (tamano real), sin 'ajustar a pagina'")
c.saveState()
c.translate(-130.5, 0)
c.rotate(90)
c.drawCentredString(0, -2, "control: 120,0 mm")
c.restoreState()
c.save()

esquinas = {i: [[x - LADO / 2, y + LADO / 2], [x + LADO / 2, y + LADO / 2], [x + LADO / 2, y - LADO / 2], [x - LADO / 2, y - LADO / 2]]
            for i, (x, y) in MARCAS.items()}
(AQUI / "hoja.json").write_text(json.dumps(dict(puntos_mm=PUNTOS, aruco="DICT_4X4_50", esquinas_mm=esquinas), indent=1))
print("hoja.pdf y hoja.json listos:", len(PUNTOS), "puntos")
