#!/usr/bin/env python3
"""Prueba el modelo en una foto REAL de la vista nueva con posicion conocida. Orientacion medida en la foto: rangos a lo largo del eje horizontal (8 a la izquierda, 1 a la derecha), columnas a..h de abajo hacia arriba (a1 = esquina inferior derecha).
  python vision_yolo/probar_real.py foto.jpg "e1:wK,c3:wQ,..." pesos.pt salida.jpg [--conf 0.10]"""
import sys, cv2, numpy as np
from ultralytics import YOLO
foto, verdad, pesos, salida = sys.argv[1:5]; conf = float(sys.argv[6]) if len(sys.argv) > 6 else 0.10
verdad = dict(x.split(":") for x in verdad.split(",")); img = cv2.imread(foto); L = np.load(str(__import__("pathlib").Path(foto).parent / "lattice_nueva.npy")).reshape(-1, 2)
H, _ = cv2.findHomography(np.array([[j, i] for i in range(7) for j in range(7)], np.float32), L); px = lambda s, t: (lambda w: w[:2] / w[2])(H @ np.array([s, t, 1.0]))
quads = {f"{'abcdefgh'[7 - r]}{8 - c}": np.array([px(c - 1, r - 1), px(c, r - 1), px(c, r), px(c - 1, r)]) for r in range(8) for c in range(8)}; cen = {k: v.mean(0) for k, v in quads.items()}
m = YOLO(pesos); res = m.predict(img, imgsz=1280, conf=conf, verbose=False)[0]; det = {}; extra = []
for b in res.boxes:
    x0, y0, x1, y1 = b.xyxy[0].tolist(); base = np.array([(x0 + x1) / 2, y1 - 0.15 * (y1 - y0)]); sq = min(cen, key=lambda k: np.hypot(*(cen[k] - base))); c = (m.names[int(b.cls)], float(b.conf), (x0, y0, x1, y1))
    if sq not in det or c[1] > det[sq][1]: det[sq] = c
ok_t = ok_c = 0
print(f"{'casilla':8s} {'esperado':9s} {'modelo':16s}")
for sq in sorted(verdad): d = det.get(sq); t = verdad[sq]; ok_t += bool(d and d[0] == t and d[1] >= 0.25); ok_c += bool(d and d[0][0] == t[0]); print(f"{sq:8s} {t:9s} {(d[0] + f' {d[1]:.2f}') if d else '-- no la ve --':16s} {'OK' if d and d[0] == t else ('color ok, tipo mal' if d and d[0][0] == t[0] else ('COLOR MAL' if d else ''))}")
fp = [(sq, d[0], round(d[1], 2)) for sq, d in det.items() if sq not in verdad]; print(f"\npiezas bien (tipo+color, conf>=0.25): {ok_t}/{len(verdad)} | color bien: {ok_c}/{len(verdad)} | detecciones en casillas VACIAS: {len(fp)} {fp}")
vis = img.copy()
for k, q in quads.items(): cv2.polylines(vis, [q.astype(np.int32)], True, (255, 255, 255), 1)
for sq, (c, cf, (x0, y0, x1, y1)) in det.items(): col = (0, 200, 0) if verdad.get(sq) == c else (0, 0, 255); cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), col, 2); cv2.putText(vis, f"{sq} {c} {cf:.2f}", (int(x0), int(y0) - 6), 0, 0.75, (0, 255, 255), 2)
for sq in verdad:
    if sq not in det: cv2.putText(vis, f"{sq}? falta {verdad[sq]}", tuple(int(v) for v in cen[sq] - [50, 0]), 0, 0.8, (255, 0, 255), 2)
cv2.imwrite(salida, vis)
