"""Hoja vectorial de etiquetas distintas; no modifica calibración ni hardware."""
from pathlib import Path
import sys,json
import cv2
sys.path.append('/usr/lib/python3/dist-packages')
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
root=Path(__file__).resolve().parents[1]
out=root/'reports/aruco_gripper_print';out.mkdir(parents=True,exist_ok=True)
pdf=out/'ArUco_pequenos_24_IDS_12_a_35_A4.pdf'
c=canvas.Canvas(str(pdf),pagesize=A4)
c.setTitle('24 ArUcos pequenos - 10 mm negro / 14 mm etiqueta - escala 100%')
def text(x,y,s,size=10):
 c.setFillColorRGB(0,0,0);c.setFont('Helvetica',size);c.drawString(x*mm,y*mm,s)
text(18,279,'24 ArUcos pequenos para recortar y pegar',17)
text(18,268,'DICT_4X4_50 | IDs 12 a 35 | un ID distinto por ubicacion')
text(18,259,'Negro: 10 x 10 mm. Etiqueta: 14 x 14 mm (2 mm blancos por lado).')
text(18,250,'Imprimir A4 al 100%, sin ajustar a pagina. Conservar todo el borde blanco.')
d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
for i in range(24):
 ident=12+i;x=23+(i%6)*30;y=211-(i//6)*40
 pattern=cv2.aruco.generateImageMarker(d,ident,6)
 c.setFillColorRGB(0,0,0)
 for r in range(6):
  for col in range(6):
   if pattern[r,col]==0:c.rect((x+2+col*10/6)*mm,(y+2+(5-r)*10/6)*mm,10/6*mm,10/6*mm,fill=1,stroke=0)
 c.setStrokeColorRGB(.65,.65,.65);c.setLineWidth(.3)
 for dx,dy in [(0,0),(14,0),(0,14),(14,14)]:
  sx=-1 if dx==0 else 1;sy=-1 if dy==0 else 1
  c.line((x+dx+sx*.5)*mm,(y+dy)*mm,(x+dx+sx*2)*mm,(y+dy)*mm)
  c.line((x+dx)*mm,(y+dy+sy*.5)*mm,(x+dx)*mm,(y+dy+sy*2)*mm)
 text(x,y-6,f'ID {ident}',9)
text(18,67,'Montaje: superficie plana, sin doblar el patron ni tapar tornillos.',9)
text(18,60,'Preferir cuerpo fijo del gripper. En dedos moviles hace falta compensar apertura.',9)
text(18,53,'Esta hoja no configura la deteccion multiple ni cambia la calibracion del robot.',9)
c.setStrokeColorRGB(0,0,0);c.setLineWidth(.7)
c.line(23*mm,32*mm,73*mm,32*mm)
for i in range(6):c.line((23+10*i)*mm,32*mm,(23+10*i)*mm,35*mm)
text(23,23,'Esta linea debe medir 50 mm.',9)
c.save()
print(pdf)
