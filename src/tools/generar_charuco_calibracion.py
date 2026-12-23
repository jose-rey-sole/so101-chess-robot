"""Patron metrico A4 6x8, 30/22 mm, sin modificar calibraciones activas."""
import json,zlib
from pathlib import Path
import cv2,numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'calibration'/'patterns';OUT.mkdir(exist_ok=True)
board=cv2.aruco.CharucoBoard((6,8),.030,.022,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
pattern=board.generateImage((1800,2400),marginSize=0,borderBits=1)
png=OUT/'ChArUco_A4_6x8_30mm.png';cv2.imwrite(str(png),pattern)
mm=72/25.4
def rect(x,y,w,h):return f'{x*mm:.6f} {y*mm:.6f} {w*mm:.6f} {h*mm:.6f} re f\n'
def label(x,y,size,text):return f'BT /F1 {size} Tf {x*mm:.6f} {y*mm:.6f} Td ({text}) Tj ET\n'
commands='0 g\n'+label(15,284,11,'ChArUco 6 x 8 | square 30 mm | marker 22 mm')+label(15,278,9,'DICT_5X5_100 | PRINT ACTUAL SIZE / 100% - NO FIT TO PAGE')
# Raster a escala exacta: patron 180x240 mm, margen 15 mm.
commands+=f'q {180*mm:.6f} 0 0 {240*mm:.6f} {15*mm:.6f} {30*mm:.6f} cm /Im0 Do Q\n'
commands+=rect(15,17,100,.25)
for x in range(0,101,10):commands+=rect(15+x-.1,15,.2,4 if x%50 else 6)
commands+=label(15,9,9,'Check: line from 0 to 100 must measure exactly 100 mm.')
commands+=label(130,18,9,'Pattern: 180 x 240 mm')+label(130,12,9,'Mount flat on rigid backing.')
data=zlib.compress(pattern.tobytes(),9);content=commands.encode('ascii')
objects={1:b'<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>',2:b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',3:f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {210*mm:.6f} {297*mm:.6f}] /Resources << /XObject << /Im0 4 0 R >> /Font << /F1 6 0 R >> >> /Contents 5 0 R >>'.encode(),4:f'<< /Type /XObject /Subtype /Image /Width 1800 /Height 2400 /ColorSpace /DeviceGray /BitsPerComponent 8 /Interpolate false /Filter /FlateDecode /Length {len(data)} >>\nstream\n'.encode()+data+b'\nendstream',5:f'<< /Length {len(content)} >>\nstream\n'.encode()+content+b'\nendstream',6:b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'}
pdf=bytearray(b'%PDF-1.6\n%\xe2\xe3\xcf\xd3\n');offsets={}
for n,obj in objects.items():offsets[n]=len(pdf);pdf+=f'{n} 0 obj\n'.encode()+obj+b'\nendobj\n'
xref=len(pdf);pdf+=b'xref\n0 7\n0000000000 65535 f \n'+b''.join(f'{offsets[n]:010d} 00000 n \n'.encode() for n in range(1,7))+f'trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()
path=OUT/'ChArUco_A4_6x8_30mm.pdf';path.write_bytes(pdf)
spec=dict(cols=6,rows=8,square_m=.030,marker_m=.022,dictionary='DICT_5X5_100',page_mm=[210,297],pattern_mm=[180,240],print_scale_percent=100,reference_line_mm=100,active_calibration_changed=False)
(OUT/'ChArUco_A4_6x8_30mm.json').write_text(json.dumps(spec,indent=2))
cc,ids,_,_=cv2.aruco.CharucoDetector(board).detectBoard(pattern)
assert cc is not None and len(cc)==35,'Detector no recupera las 35 esquinas'
print(path);print('Verificacion: 35/35 esquinas; 24 marcadores; patron 180x240 mm; A4 210x297 mm.')
