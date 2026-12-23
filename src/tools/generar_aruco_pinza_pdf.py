#!/usr/bin/env python3
"""PDF vectorial A4, ArUco exactos; no abre cámaras ni motores ni cambia calibración."""
from pathlib import Path
import json,sys,math
import cv2,numpy as np
try:
 from reportlab.pdfgen import canvas
 from reportlab.lib.pagesizes import A4
 from reportlab.lib.units import mm
except ImportError:
 # Ubuntu's reportlab is available for this project's CPython 3.10.
 sys.path.append('/usr/lib/python3/dist-packages')
 from reportlab.pdfgen import canvas
 from reportlab.lib.pagesizes import A4
 from reportlab.lib.units import mm

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/aruco_gripper_print';OUT.mkdir(parents=True,exist_ok=True)
PDF=OUT/'ArUco_Robonine_pinza_10mm_y_soporte_25mm_A4.pdf'
D=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
W,H=A4
c=canvas.Canvas(str(PDF),pagesize=A4,pageCompression=1)
c.setTitle('ArUco Robonine: pinza 10 mm y soporte fijo 25 mm — escala 1:1')
c.setAuthor('Proyecto SO-101 Chess Robot')
c.setSubject('Marcadores OpenCV DICT_4X4_50; márgenes blancos conservados; PDF vectorial en milímetros')
records=[]

def text(x,y,s,size=10,bold=False):
 c.setFont('Helvetica-Bold' if bold else 'Helvetica',size);c.setFillColorRGB(0,0,0);c.drawString(x*mm,y*mm,s)

def lines(x,y,items,size=10,leading=5):
 for s in items:text(x,y,s,size);y-=leading
 return y

def marker(x,y,side,margin,identifier):
 # x,y designate lower-left of the complete white sticker. Marker includes black border.
 total=side+2*margin;pattern=cv2.aruco.generateImageMarker(D,identifier,6,borderBits=1)
 c.setFillColorRGB(1,1,1);c.rect(x*mm,y*mm,total*mm,total*mm,fill=1,stroke=0)
 cell=side/6
 c.setFillColorRGB(0,0,0)
 for row in range(6):
  for col in range(6):
   if pattern[row,col]==0:
    c.rect((x+margin+col*cell)*mm,(y+margin+(5-row)*cell)*mm,cell*mm,cell*mm,fill=1,stroke=0)
 # Crop marks stay outside the white quiet zone, not around the black border.
 c.setStrokeColorRGB(.65,.65,.65);c.setLineWidth(.3)
 for dx,dy in [(0,0),(total,0),(0,total),(total,total)]:
  sx=-1 if dx==0 else 1;sy=-1 if dy==0 else 1
  c.line((x+dx+sx*.5)*mm,(y+dy)*mm,(x+dx+sx*2.5)*mm,(y+dy)*mm)
  c.line((x+dx)*mm,(y+dy+sy*.5)*mm,(x+dx)*mm,(y+dy+sy*2.5)*mm)
 records.append(dict(id=identifier,dictionary='DICT_4X4_50',black_side_mm=side,white_margin_each_mm=margin,total_side_mm=total,pdf_black_lower_left_mm=[x+margin,y+margin],page=c.getPageNumber()))
 # Separate PNG for inspection, carrying DPI metadata isn't needed for the vector PDF.
 cv2.imwrite(str(OUT/f'ID{identifier}_{side:g}mm_preview.png'),cv2.copyMakeBorder(cv2.aruco.generateImageMarker(D,identifier,600),120,120,120,120,cv2.BORDER_CONSTANT,value=255))

def ruler(x,y):
 c.setStrokeColorRGB(0,0,0);c.setLineWidth(.6)
 c.line(x*mm,y*mm,(x+50)*mm,y*mm)
 for i in range(51):
  tick=3 if i%10==0 else (2 if i%5==0 else 1)
  c.line((x+i)*mm,y*mm,(x+i)*mm,(y+tick)*mm)
 text(x,y-5,'0',8);text(x+45,y-5,'50 mm',8)
 text(x,y+8,'Control de escala: esta línea debe medir exactamente 50 mm.',9)

def header(title,subtitle):
 text(18,278,title,17,True);text(18,270,subtitle,10)
 lines(18,259,['IMPRIMIR A TAMAÑO REAL / 100 %. NO ajustar, encoger ni ampliar a página.',
  'A4 vertical (210 x 297 mm). Impresión mate, negro intenso, sin plastificado brillante.'],10)

header('ArUco para un dedo del Robonine','Opción compacta: ID 10 | DICT_4X4_50 | borde negro de una celda')
marker(35,210,10,2,10)
text(62,225,'CUADRADO NEGRO: 10.0 x 10.0 mm',11,True)
text(62,217,'Etiqueta completa: 14.0 x 14.0 mm',11)
text(62,209,'Conservar los 2 mm de blanco alrededor.',10)
text(18,191,'Dimensiones analizadas en el CAD',12,True)
lines(18,183,[
 'Las dos mordazas tienen una cara plana candidata de ~16 mm de ancho.',
 'La etiqueta de 14 mm cabe geométricamente; deja ~1 mm lateral por lado.',
 'El ajuste se comprobó sobre triángulos planos de jaw_1_print y jaw_2_print,',
 'no solo sobre la caja exterior. La visibilidad desde la cámara no está validada.',
 'No pegar sobre el pad de contacto, sobre tornillos ni doblando aristas.'])
text(18,151,'Importante para el PBVS actual',12,True)
lines(18,143,[
 'Este dedo se mueve al abrir/cerrar: el ArUco NO queda rígido respecto al TCP.',
 'Una transformación marca_tcp constante solo es válida para la apertura anclada.',
 'Para distintas aperturas/piezas hace falta compensar ese movimiento o usar',
 'la alternativa fija de la página 2. Pegar la etiqueta no activa PBVS por sí solo.'])
text(18,117,'Parámetros de esta etiqueta',12,True)
lines(18,109,[
 'id_marca = 10       lado_marca_mm = 10.0       diccionario = DICT_4X4_50',
 'El lado es el cuadrado NEGRO exterior, no la etiqueta blanca de 14 mm.',
 'El valor actual por defecto es 25 mm: debe indicarse 10 mm al anclar esta etiqueta.',
 'No usar la calibración vieja después de recolocar o cambiar el tamaño del marcador.'])
text(18,83,'Detección esperada (estimación, no prueba de cámara)',11,True)
lines(18,75,[
 'Con fx ~1350 px: 10 mm frontales ocupan ~34 px a 40 cm y ~23 px a 60 cm.',
 'Con mucha inclinación ocupan menos; si pierde detección, usar el soporte fijo.',
 'Montar sobre superficie plana y verificar con la cámara fija antes de mover.'],9)
ruler(25,37);text(18,15,'Página 1/2 · Diseño 2026-12-02 · No se movió el robot ni se modificó su configuración.',8)
c.showPage()
header('Alternativa recomendada: cuerpo fijo','ID 11 | DICT_4X4_50 | soporte rígido solidario al cuerpo del gripper')
marker(35,193,25,4,11)
text(82,221,'CUADRADO NEGRO: 25.0 x 25.0 mm',11,True)
text(82,213,'Etiqueta completa: 33.0 x 33.0 mm',11)
text(82,205,'Margen blanco de 4 mm por lado.',10)
text(18,176,'Por qué prefiero esta opción para jugar',12,True)
lines(18,168,[
 'La cámara fija estima la pose de la marca y el código la transforma al TCP.',
 'En el cuerpo rígido esa relación no cambia con la apertura de los dedos.',
 'El patrón mayor mejora su tamaño en imagen respecto a la etiqueta pequeña.',
 'Orientar el soporte hacia la cámara fija; que no tape la muñeca ni el campo de agarre.'])
text(18,141,'Montaje: necesita una plaquita o soporte plano',12,True)
lines(18,133,[
 'Reservar 33 x 33 mm para la etiqueta y sujetar la placa al cuerpo rígido.',
 'No se verificó en CAD una cara continua de 33 x 33 mm libre de agujeros:',
 'esta página NO garantiza que pueda pegarse directamente sin soporte.',
 'No dejar la placa entrando en el recorrido de las mordazas o piezas vecinas.'])
text(18,106,'Parámetros y anclaje posterior',12,True)
lines(18,98,[
 'id_marca = 11       lado_marca_mm = 25.0       diccionario = DICT_4X4_50',
 'El software actual admite cambiar el ID, pero hay que anclar marca_tcp',
 'después de fijar la placa. No se ha hecho ese anclaje en esta entrega.',
 'La cámara debe ver el marcador completo; comprobarlo en varias posturas.'])
text(18,72,'Antes de recortar',11,True)
lines(18,64,[
 'Medir el negro con regla: 25 mm aquí / 10 mm en página 1. Si no coincide,',
 'corregir la escala de impresión. Cortar por las marcas externas y conservar el blanco.',
 'Usar una sola copia por ID visible en la escena. Las dos opciones tienen IDs distintos.'],9)
ruler(25,35);text(18,15,'Página 2/2 · El tamaño físico medido debe coincidir con el valor usado por solvePnP.',8)
c.save()
(OUT/'print_spec.json').write_text(json.dumps(dict(pdf=str(PDF),page_size_mm=[210,297],markers=records,print_scale_percent=100,robot_or_camera_executed=False,calibration_changed=False),indent=2)+'\n')
print(PDF)
