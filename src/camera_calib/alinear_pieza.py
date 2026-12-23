#!/usr/bin/env python3
"""Desfase de la pieza respecto a los pads, medido con la CAMARA DE MUNECA justo antes de cerrar (pads abiertos a altura de agarre): base del peon (oscura o cian) en la parte VISIBLE bajo las puntas de los pads;
centro de la base = fondo del blob menos el radio (13.05 mm * escala), centro en X = punto medio de la cuerda de la base. Se compara con el pixel del suelo bajo el TCP c* = (520.5, 345.6 - 2.4*(incl-11.5)) (calibrado con ChArUco).
Devuelve (radial_mm, tangencial_mm): radial > 0 = la pieza esta mas FUERA (lejos del robot) que el centro de los pads -> mover el TCP hacia fuera.
  ./py.sh camera_calib/alinear_pieza.py FOTO.jpg --tilt 15"""
import sys, argparse
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
from localize_platform import load_intrinsics

def desfase(img, tilt, escala=8.2, K=None, D=None, color=None):
    """color: 'N' (pieza oscura), 'B' (pieza clara) o None (cualquiera). Busca la pieza SOLO en la ventana entre los pads alrededor de c* (asi no se confunde con las vecinas)."""
    if K is not None: img = cv2.undistort(img, K, D)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((h < 8) | (h > 172)) & (s > 150) & (v > 40)).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    ks = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > 3000 and st[k, cv2.CC_STAT_TOP] <= 25]
    if len(ks) < 2: return None, "no veo los dos dedos"
    y_tip = int(max(st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] for k in ks)); cs = np.array([520.5, 345.6 - 2.4 * (tilt - 11.5)]); R = 13.05 * escala
    dark = (v < 40); clara = ((s < 105) & (v > 125)) | ((h > 80) & (h < 105) & (s > 40) & (v > 150)); m = (dark if color == "N" else clara if color == "B" else (dark | clara)).astype(np.uint8)
    m[:y_tip + 6] = 0; m[int(cs[1] + 1.7 * R):] = 0; m[:, :int(cs[0] - 1.6 * R)] = 0; m[:, int(cs[0] + 1.6 * R):] = 0                         # ventana entre los pads alrededor de c*
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)); n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(m)
    if n2 < 2: return None, "no veo la pieza bajo las puntas de los pads"
    k = 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA])); ys, xs = np.nonzero(lab2 == k)
    if st2[k, cv2.CC_STAT_AREA] < 4000: return None, f"blob de pieza pequeno ({st2[k, cv2.CC_STAT_AREA]} px)"
    y_bot = int(ys.max()); fila = np.abs(ys - (y_bot - 22)) <= 3; xc = float(xs[fila].mean()); yc = y_bot - R; e_px = np.array([xc, yc]) - cs
    return dict(rad_mm=float(e_px[1] / escala), tan_mm=float(e_px[0] / escala), centro_px=(xc, yc), y_bot=y_bot, area=int(st2[k, cv2.CC_STAT_AREA]), cstar=cs.tolist(), saturado=bool(y_bot >= int(cs[1] + 1.7 * R) - 2)), "ok"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("img"); ap.add_argument("--tilt", type=float, default=12.0); ap.add_argument("--out"); ap.add_argument("--color", choices=["N", "B"]); a = ap.parse_args()
    K, D, _, _ = load_intrinsics("wrist"); im = cv2.imread(a.img); r, msg = desfase(im, a.tilt, K=K, D=D, color=a.color)
    print(msg if r is None else f"pieza respecto al centro de los pads: radial {r['rad_mm']:+.1f} mm (>0 = mas lejos del robot), tangencial {r['tan_mm']:+.1f} mm | base: centro {np.round(r['centro_px'])} px, fondo y={r['y_bot']}, c*={np.round(r['cstar'],1)}")
    if a.out and r is not None:
        o = cv2.undistort(im, K, D); cv2.circle(o, (int(r['centro_px'][0]), int(r['centro_px'][1])), 8, (0, 255, 255), -1); cv2.drawMarker(o, (int(r['cstar'][0]), int(r['cstar'][1])), (255, 0, 255), cv2.MARKER_CROSS, 40, 3); cv2.imwrite(a.out, o)
