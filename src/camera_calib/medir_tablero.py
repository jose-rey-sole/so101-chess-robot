#!/usr/bin/env python3
"""Mide la geometria REAL del tablero con la camara fija, usando el ChArUco impreso (tamano conocido con regla) como regla metrica.
  ./py.sh camera_calib/medir_tablero.py A_con_patron.png B_tablero_libre.png
A: foto con el ChArUco pegado plano sobre el tablero (da la homografia imagen->plano en mm, sin depender de la escala absoluta de la camara).
B: foto del tablero libre, misma camara sin tocar (esquinas interiores 7x7 del cuadriculado). Salida: separacion de esquinas por fila/columna, giro e irregularidad."""
import sys, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
import calibrate_intrinsics as ci
from localize_platform import load_intrinsics

def main():
    A = cv2.imread(sys.argv[1]); B = cv2.imread(sys.argv[2]); K, D, size, _ = load_intrinsics("global")
    spec = json.load(open(sys.argv[3] if len(sys.argv) > 3 else ROOT / "reports/phase5_handeye/charuco_tablero.json"))      # 3er argumento: json del patron IMPRESO usado en la foto A
    ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = spec["square_m"], spec["marker_m"], spec.get("cols", 6), spec.get("rows", 8)
    board = ci.make_board(); cc, cid, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY))
    if cc is None or len(cc) < 12: raise SystemExit(f"ChArUco en A: solo {0 if cc is None else len(cc)} esquinas")
    obj, imgp = board.matchImagePoints(cc, cid); obj = obj.reshape(-1, 3)[:, :2] * 1000.0; imgp = imgp.reshape(-1, 1, 2).astype(np.float32)
    und = cv2.undistortPoints(imgp, K, D, P=K).reshape(-1, 2)
    H, inl = cv2.findHomography(und, obj, cv2.RANSAC, 1.5); pred = cv2.perspectiveTransform(und.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(pred - obj, axis=1); print(f"ChArUco en A: {len(cc)} esquinas, homografia: error medio {err.mean():.2f} mm, max {err.max():.2f} mm (casilla del patron {spec['square_m']*1000:.4f} mm)")
    gB = cv2.cvtColor(B, cv2.COLOR_BGR2GRAY); x0, y0, x1, y1 = 520, 120, 1420, 1050; roi = cv2.GaussianBlur(gB[y0:y1, x0:x1], (0, 0), 2)      # zona del tablero (camara fija)
    ok, c7 = cv2.findChessboardCorners(roi, (7, 7), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok: raise SystemExit("no encuentro las 49 esquinas interiores del tablero en B")
    c7 = (c7 + np.array([x0, y0], np.float32)).astype(np.float32); c7 = cv2.cornerSubPix(gB, c7, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.005))
    u = cv2.undistortPoints(c7.reshape(-1, 1, 2).astype(np.float32), K, D, P=K); P = cv2.perspectiveTransform(u, H).reshape(7, 7, 2)          # [fila, col, xy] en mm del marco del patron
    dx = np.linalg.norm(np.diff(P, axis=1), axis=2); dy = np.linalg.norm(np.diff(P, axis=0), axis=2)
    print("\nseparacion entre esquinas vecinas del tablero (mm):")
    print(f"  a lo largo de las FILAS    (6 pasos por fila, 7 filas): media {dx.mean():.2f}  min {dx.min():.2f}  max {dx.max():.2f}  desv {dx.std():.2f}")
    print(f"  a lo largo de las COLUMNAS (6 pasos por col., 7 col.):  media {dy.mean():.2f}  min {dy.min():.2f}  max {dy.max():.2f}  desv {dy.std():.2f}")
    print("  por columna de esquinas (media de los pasos verticales):", np.round(dy.mean(0), 2)); print("  por fila de esquinas (media de los pasos horizontales):  ", np.round(dx.mean(1), 2))
    # ajuste afin/similitud de la rejilla ideal a las esquinas medidas
    gx, gy = np.meshgrid(np.arange(7), np.arange(7)); G = np.c_[gx.ravel(), gy.ravel()].astype(float); Q = P.reshape(-1, 2)
    M = np.c_[G, np.ones(49)]; A_aff, *_ = np.linalg.lstsq(M, Q, rcond=None); res = np.linalg.norm(M @ A_aff - Q, axis=1)
    print(f"\najuste de rejilla regular (afin): vector columna {np.round(A_aff[0],2)} mm, vector fila {np.round(A_aff[1],2)} mm; residuo medio {res.mean():.2f} mm, max {res.max():.2f} mm")
    sx, sy = np.linalg.norm(A_aff[0]), np.linalg.norm(A_aff[1]); ang = np.degrees(np.arccos(np.clip(A_aff[0] @ A_aff[1] / (sx * sy), -1, 1)))
    print(f"paso medio: {sx:.3f} mm (a lo largo de las filas) y {sy:.3f} mm (a lo largo de las columnas); angulo entre ejes {ang:.2f} deg; 8 casillas = {8*sx:.1f} x {8*sy:.1f} mm")
    np.save(str(ROOT / "reports/phase5_handeye/esquinas_tablero_mm.npy"), P); np.save(str(ROOT / "reports/phase5_handeye/H_tablero.npy"), H)

if __name__ == "__main__": main()
