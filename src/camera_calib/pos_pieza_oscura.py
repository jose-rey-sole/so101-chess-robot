#!/usr/bin/env python3
"""Posicion de una pieza OSCURA (negra) sobre el tablero vivo con la camara fija: blob oscuro cerca de la casilla, centro -> desplazamiento en mm respecto al centro de la casilla (escala local de la rejilla 33x28), con correccion de paralaje de la altura media (15 mm).
Imprime 'dx dy' (mundo, mm) compatible con campana.py --src_err.   ./py.sh camera_calib/pos_pieza_oscura.py CASILLA [--imagen f.jpg]"""
import sys, argparse, urllib.request
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
from verificar_fija import centers
ap = argparse.ArgumentParser(); ap.add_argument("sq"); ap.add_argument("--imagen"); ap.add_argument("--hmed", type=float, default=15.0); a = ap.parse_args()
im = cv2.imread(a.imagen) if a.imagen else cv2.imdecode(np.frombuffer(urllib.request.urlopen("http://127.0.0.1:8766/fixed_raw.jpg", timeout=5).read(), np.uint8), cv2.IMREAD_COLOR)
C, Hh = centers(np.load(ROOT / "reports/phase5_handeye/lattice_fija_px.npy")); c = np.array(C[(a.sq[0], int(a.sq[1]))]); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
m = (hsv[..., 2] < 75).astype(np.uint8); roi = np.zeros_like(m); cv2.circle(roi, (int(c[0]), int(c[1])), 95, 1, -1); m = cv2.morphologyEx(m & roi, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
if n < 2: raise SystemExit("no veo ninguna pieza oscura en esa casilla")
k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); u = cen[k]; Hi = np.linalg.inv(Hh); q = lambda p: (lambda w: w[:2] / w[2])(Hi @ np.array([p[0], p[1], 1.0])); dc = q(u) - q(c); dx, dy = -dc[0] * 33.0, dc[1] * 28.0
cam = np.array([2.9, 144.4]); xy_sq = None
# paralaje: el centroide de una pieza de altura media hmed se ve desplazado hacia FUERA del nadir de la camara (z=432 mm) en hmed/432 de la distancia al nadir
from so101_kin import load_config; sys.path.insert(0, str(ROOT / "control")); from chess_board import Board; w = np.array(Board(load_config(), "black").square_center(a.sq)[:2]) * 1000.0
corr = -(a.hmed / 432.2) * (w - cam); print(f"{a.sq}: blob oscuro area {st[k, cv2.CC_STAT_AREA]} px, centroide {np.round(u)} | desplazamiento bruto dx={dx:+.1f} dy={dy:+.1f} mm | paralaje {corr[0]:+.1f},{corr[1]:+.1f} mm")
print(f"{dx + corr[0]:.1f} {dy + corr[1]:.1f}")
