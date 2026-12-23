#!/usr/bin/env python3
"""ChArUco para calibrar la punta (camara de muneca + camara fija). A4 apaisado, 100 % (PDF con /PrintScaling /None), con regla de verificacion (barra de 100 mm y cuadrado de 20 mm).
15 x 10 casillas de 17 mm (255 x 170 mm), marcador 12.5 mm, DICT_5X5_100 (75 ids). La camara de muneca a 20-60 mm del papel ve ~110-170 mm: >= 6 casillas -> decenas de esquinas; la fija (3.4 px/mm) ve cada casilla en 58 px.
  ./py.sh tools/generar_charuco.py            ->  reports/charuco/charuco_A4.pdf (+ png) y reports/phase5_handeye/charuco_tablero.json"""
import sys, json, zlib, argparse
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
ap = argparse.ArgumentParser(); ap.add_argument("--cols", type=int, default=15); ap.add_argument("--rows", type=int, default=10); ap.add_argument("--square_mm", type=float, default=17.0); ap.add_argument("--marker_mm", type=float, default=12.5); a = ap.parse_args()
DPI = 300; PXMM = DPI / 25.4; PW, PH = int(round(297 * PXMM)), int(round(210 * PXMM))
board = cv2.aruco.CharucoBoard((a.cols, a.rows), a.square_mm / 1000, a.marker_mm / 1000, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
w, h = int(round(a.cols * a.square_mm * PXMM)), int(round(a.rows * a.square_mm * PXMM)); img = board.generateImage((w, h), marginSize=0, borderBits=1)
page = np.full((PH, PW, 3), 255, np.uint8); ox = (PW - w) // 2; oy = int(round(12 * PXMM)); page[oy:oy + h, ox:ox + w] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
cv2.rectangle(page, (ox, oy), (ox + w, oy + h), (0, 0, 0), 2)
mm = lambda v: int(round(v * PXMM)); yb = oy + h + mm(12); F = cv2.FONT_HERSHEY_SIMPLEX
x0 = ox; cv2.line(page, (x0, yb), (x0 + mm(100), yb), (0, 0, 0), 4)                                      # barra de 100 mm con marcas cada 10 mm
for i in range(11): cv2.line(page, (x0 + mm(10 * i), yb - mm(2.5 if i % 5 else 4)), (x0 + mm(10 * i), yb + mm(2.5 if i % 5 else 4)), (0, 0, 0), 3)
cv2.putText(page, "BARRA = 100 mm exactos", (x0, yb + mm(11)), F, 1.0, (0, 0, 0), 2)
cv2.rectangle(page, (x0 + mm(130), yb - mm(10)), (x0 + mm(150), yb + mm(10)), (0, 0, 0), 3); cv2.putText(page, "20 x 20 mm", (x0 + mm(120), yb + mm(19)), F, 0.8, (0, 0, 0), 2)
cv2.putText(page, f"ChArUco {a.cols}x{a.rows} | casilla {a.square_mm:g} mm | marcador {a.marker_mm:g} mm | DICT_5X5_100", (x0 + mm(165), yb - mm(3)), F, 0.9, (0, 0, 0), 2)
cv2.putText(page, "IMPRIMIR AL 100 % (tamano real, SIN ajustar a la pagina). Comprobar la barra con regla: debe medir 100 mm.", (x0 + mm(165), yb + mm(6)), F, 0.7, (0, 0, 0), 2)
cv2.putText(page, "ARRIBA", (PW // 2 - mm(8), oy - mm(3)), F, 0.8, (0, 0, 0), 2)
out = ROOT / "reports/charuco"; out.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(out / "charuco_A4.png"), page)
rgb = cv2.cvtColor(page, cv2.COLOR_BGR2RGB); z = zlib.compress(rgb.tobytes(), 9); c = b"q 841.89 0 0 595.28 0 0 cm /Im0 Do Q"
objs = {1: b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>", 2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 841.89 595.28] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>",
        4: f"<< /Type /XObject /Subtype /Image /Width {PW} /Height {PH} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(z)} >>\nstream\n".encode() + z + b"\nendstream",
        5: f"<< /Length {len(c)} >>\nstream\n".encode() + c + b"\nendstream"}
o = bytearray(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n"); offs = {}
for n in sorted(objs): offs[n] = len(o); o += f"{n} 0 obj\n".encode() + objs[n] + b"\nendobj\n"
xr = len(o); o += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(f"{offs[n]:010d} 00000 n \n".encode() for n in sorted(objs)) + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xr}\n%%EOF\n".encode()
(out / "charuco_A4.pdf").write_bytes(bytes(o))
spec = dict(cols=a.cols, rows=a.rows, square_m=a.square_mm / 1000, marker_m=a.marker_mm / 1000, dict="DICT_5X5_100", note="ChArUco A4 apaisado generado 2026-11-15 por tools/generar_charuco.py (valores NOMINALES: verificar la barra de 100 mm impresa)")
(ROOT / "reports/phase5_handeye/charuco_tablero.json").write_text(json.dumps(spec, indent=1))
cc = board.getChessboardCorners(); print(f"PDF: {out/'charuco_A4.pdf'} | patron {a.cols*a.square_mm:g} x {a.rows*a.square_mm:g} mm, {len(cc)} esquinas interiores, {len(board.getIds())} marcadores")
# comprobacion: el detector reconoce el patron en la imagen renderizada
g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY); cch, cid, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(g); print("deteccion de prueba sobre la hoja:", 0 if cch is None else len(cch), "esquinas de", len(cc))
