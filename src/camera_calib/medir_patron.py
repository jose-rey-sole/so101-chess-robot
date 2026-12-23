#!/usr/bin/env python3
"""Mide el tamano REAL de un ChArUco ya pegado en el tablero con la camara fija, usando la homografia metrica del plano del tablero (reports/phase5_handeye/H_tablero.npy,
obtenida con el patron anterior, regla en mano). La camara no debe haberse movido.   ./py.sh camera_calib/medir_patron.py foto.png"""
import sys, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
import calibrate_intrinsics as ci
from localize_platform import load_intrinsics
img = cv2.imread(sys.argv[1]); K, D, _, _ = load_intrinsics("global"); H = np.load(ROOT / "reports/phase5_handeye/H_tablero.npy")
spec = json.load(open(ROOT / "reports/phase5_handeye/charuco_tablero.json")); ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = spec["square_m"], spec["marker_m"], spec.get("cols", 6), spec.get("rows", 8)
board = ci.make_board(); cc, cid, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
if cc is None or len(cc) < 12: raise SystemExit(f"solo {0 if cc is None else len(cc)} esquinas del ChArUco")
obj, imgp = board.matchImagePoints(cc, cid); obj = obj.reshape(-1, 3)[:, :2] * 1000.0 / spec["square_m"] / 1000.0      # coordenadas en unidades de casilla (0..6, 0..8)
u = cv2.undistortPoints(imgp.reshape(-1, 1, 2).astype(np.float32), K, D, P=K); Q = cv2.perspectiveTransform(u, H).reshape(-1, 2)    # mm del plano del tablero
M = np.c_[obj, np.ones(len(obj))]; A, *_ = np.linalg.lstsq(M, Q, rcond=None); res = np.linalg.norm(M @ A - Q, axis=1)
sx, sy = np.linalg.norm(A[0]), np.linalg.norm(A[1]); ang = np.degrees(np.arccos(A[0] @ A[1] / (sx * sy)))
print(f"ChArUco detectado: {len(cc)} esquinas | residuo del ajuste regular: medio {res.mean():.2f} mm, max {res.max():.2f} mm")
print(f"casilla REAL del patron impreso: {sx:.3f} mm (columnas) y {sy:.3f} mm (filas) | angulo entre ejes {ang:.2f} deg | diseno: {spec['square_m']*1000:.3f} mm")
print(f"patron completo: {6*sx:.1f} x {8*sy:.1f} mm (diseno {6*spec['square_m']*1000:.1f} x {8*spec['square_m']*1000:.1f})")
c = A[2] + A[0] * 3 + A[1] * 4; print(f"centro del patron en el plano del tablero (marco del patron anterior): ({c[0]:.1f}, {c[1]:.1f}) mm")
