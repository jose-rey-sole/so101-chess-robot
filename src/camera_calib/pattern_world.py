#!/usr/bin/env python3
"""Posicion REAL del ChArUco en el mundo, medida con la camara FIJA (ya localizada con el tablero, 1-2 mm): quita el error de colocar el patron a mano.
  ./py.sh camera_calib/pattern_world.py [--square d4] [--image f.png]      (el brazo no debe tapar el patron)  -> imprime el centro del patron y el --shift respecto a la casilla"""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
import cameras, board_pose as B, calibrate_intrinsics as ci
from localize_platform import load_intrinsics
from so101_kin import load_config
from chess_board import Board

ZPLANO = float(load_config()['board']['top_z_m']) * 1000.0 + 0.2                                       # plano del patron: cara del tablero de papel + el papel del ChArUco

def pattern_center_world(img=None, spec="charuco_tablero.json"):
    K, D, size, _ = load_intrinsics("global"); loc = json.load(open(ROOT / "reports/phase5_camera_pnp/localizacion.json"))
    rj = json.load(open(ROOT / "reports/phase5_handeye" / spec)); ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = rj["square_m"], rj["marker_m"], rj.get("cols", 6), rj.get("rows", 8)
    if img is None: B.lock_camera(cameras.FIXED_DEV, 600); import time; time.sleep(0.8); img = B.grab(cameras.FIXED_DEV)
    board = ci.make_board(); g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); cc, cid, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(g)
    if cc is None or len(cc) < 8: raise SystemExit(f"la camara fija ve {0 if cc is None else len(cc)} esquinas del ChArUco (hacen falta >= 8; el brazo no debe taparlo)")
    obj, imgp = board.matchImagePoints(cc, cid); obj = obj.reshape(-1, 3) * 1000.0; imgp = imgp.reshape(-1, 2)
    ok, rv, tv = cv2.solvePnP(obj, imgp, K, D, flags=cv2.SOLVEPNP_IPPE); ok, rv, tv = cv2.solvePnP(obj, imgp, K, D, rvec=rv, tvec=tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    err = float(np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, D)[0].reshape(-1, 2) - imgp, axis=1).mean())
    Rp, _ = cv2.Rodrigues(rv); Rw, _ = cv2.Rodrigues(np.array(loc["rvec"])); tw = np.array(loc["tvec_mm"]).reshape(3, 1)
    W, Hh = rj.get("cols", 6) * rj["square_m"] * 1000, rj.get("rows", 8) * rj["square_m"] * 1000
    to_world = lambda p: (Rw.T @ ((Rp @ np.array(p, float).reshape(3, 1) + tv) - tw)).ravel()
    c = to_world([W / 2, Hh / 2, 0]); ex = to_world([W, Hh / 2, 0]) - c; ey = to_world([W / 2, Hh, 0]) - c
    # el tamano de casilla supuesto puede estar mal: escala uniforme respecto a la camara hasta que el plano del patron quede a z = ZPLANO (cara del tablero + papel)
    C = (-Rw.T @ tw).ravel(); f = (C[2] - ZPLANO) / (C[2] - c[2]); c = C + f * (c - C); ex = ex * f; ey = ey * f
    return c, ex, ey, len(cc), err, f * rj["square_m"] * 1000.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--square", default=None); ap.add_argument("--image", default=None); ap.add_argument("--update", action="store_true"); ap.add_argument("--spec", default="charuco_tablero.json", help="json con square_m y marker_m del patron"); a = ap.parse_args()
    c, ex, ey, n, err, sqmm = pattern_center_world(cv2.imread(a.image) if a.image else None, a.spec)
    print(f"ChArUco en la camara fija: {n} esquinas, reproyeccion {err:.2f} px")
    print(f"tamano de casilla deducido (planos del tablero y del patron a la misma altura): {sqmm:.2f} mm (supuesto en el json: {json.load(open(ROOT / 'reports/phase5_handeye' / a.spec))['square_m']*1000:.2f})")
    if a.update:
        rp = ROOT / "reports/phase5_handeye" / a.spec; j = json.load(open(rp)); j.update(square_m=sqmm / 1000, marker_m=sqmm / 1000 * 11 / 15, note=j.get("note", "") + " | actualizado con la camara fija (escala por la altura del plano)"); json.dump(j, open(rp, "w"), indent=1); print("charuco_tablero.json actualizado")
    print(f"centro del patron en el MUNDO: x={c[0]:.1f}  y={c[1]:.1f}  z={c[2]:.1f} mm | eje de las 6 casillas apunta a ({ex[0]:+.0f},{ex[1]:+.0f}), eje de las 8 a ({ey[0]:+.0f},{ey[1]:+.0f}) (mm, semilado)")
    if a.square:
        cfg = load_config(); bd = Board(cfg, cfg["real_robot"].get("plays", "white")); sc = np.array(bd.square_center(a.square)[:2]) * 1000.0
        print(f"centro de {a.square}: ({sc[0]:.1f}, {sc[1]:.1f}) -> --shift {c[0]-sc[0]:.1f} {c[1]-sc[1]:.1f}")

if __name__ == "__main__": main()
