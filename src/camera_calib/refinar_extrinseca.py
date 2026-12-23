#!/usr/bin/env python3
"""Estima la extrinseca camara->gripper (aprox.) con UNA foto de la camara de muneca donde se detecten >=3 marcadores del ChArUco, la pose del patron en el mundo
(camara fija, aprox.) y la FK de esa pose. Sirve solo para planificar visibilidad; la buena sale de calibrateRobotWorldHandEye con muchas poses.
  ./py.sh camera_calib/refinar_extrinseca.py imagen_muneca.jpg q_deg(5) imagen_fija_con_patron.png"""
import sys, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
import calibrate_intrinsics as ci
from localize_platform import load_intrinsics
from so101_kin import SO101Kin, load_config
import handeye_capture as H
spec = json.load(open(ROOT / "reports/phase5_handeye/charuco_tablero.json")); ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = spec["square_m"], spec["marker_m"], spec.get("cols", 6), spec.get("rows", 8)
board = ci.make_board(); Kw, Dw, _, _ = load_intrinsics("wrist"); Kg, Dg, _, _ = load_intrinsics("global")
def T(R, t): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.asarray(t).ravel(); return M
# 1) pose del patron en el mundo con la camara fija
imf = cv2.imread(sys.argv[3]); cc, cid, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(cv2.cvtColor(imf, cv2.COLOR_BGR2GRAY))
obj, imgp = board.matchImagePoints(cc, cid); obj = obj.reshape(-1, 3) * 1000.0; imgp = imgp.reshape(-1, 2)
ok, rv, tv = cv2.solvePnP(obj, imgp, Kg, Dg, flags=cv2.SOLVEPNP_IPPE); ok, rv, tv = cv2.solvePnP(obj, imgp, Kg, Dg, rvec=rv, tvec=tv, useExtrinsicGuess=True)
loc = json.load(open(ROOT / "reports/phase5_camera_pnp/localizacion.json")); Rwc, _ = cv2.Rodrigues(np.array(loc["rvec"])); T_cw_f = T(Rwc, np.array(loc["tvec_mm"]))      # mundo -> camara fija
Rp, _ = cv2.Rodrigues(rv); T_cp_f = T(Rp, tv); T_wp = np.linalg.inv(T_cw_f) @ T_cp_f                                                                           # patron -> mundo
T_wp[2, 3] = 10.3                                                                    # la altura del plano del tablero se conoce (10.3 mm); la z que da la camara fija esta sesgada
print("patron en el mundo (aprox.): origen", np.round(T_wp[:3, 3], 1), "| eje x", np.round(T_wp[:3, 0], 2), "eje y", np.round(T_wp[:3, 1], 2))
# 2) pose del patron respecto a la camara de muneca con los marcadores detectados
imw = cv2.imread(sys.argv[1]); g = cv2.cvtColor(imw, cv2.COLOR_BGR2GRAY); d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; c, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(g)
if ids is None or len(ids) < 3: raise SystemExit("hacen falta >=3 marcadores en la foto de muneca")
allids = board.getIds().ravel().tolist(); objs = board.getObjPoints(); P, Q = [], []
for i, q in zip(ids.ravel(), c):
    P.append(np.array(objs[allids.index(int(i))]).reshape(4, 3) * 1000.0); Q.append(q.reshape(4, 2))
P, Q = np.vstack(P), np.vstack(Q); ok, rv2, tv2, _ = cv2.solvePnPRansac(P, Q, Kw, Dw, flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=4.0)
err = np.linalg.norm(cv2.projectPoints(P, rv2, tv2, Kw, Dw)[0].reshape(-1, 2) - Q, axis=1).mean(); print(f"marcadores {sorted(ids.ravel().tolist())}: reproyeccion {err:.2f} px")
R2, _ = cv2.Rodrigues(rv2); T_cp_w = T(R2, tv2)                                                                                                                # patron -> camara de muneca
# 3) FK y extrinseca
cfg = load_config(); kin = SO101Kin(cfg=cfg); geo = H.Geo(kin); q = np.radians([float(x) for x in sys.argv[2].split(",")]); Rg, tg = geo.gripper(q); T_wg = T(Rg, tg)
T_wc = T_wp @ np.linalg.inv(T_cp_w); T_gc = np.linalg.inv(T_wg) @ T_wc
Rn, tn = geo.nominal_cam2gripper(); ang = np.degrees(np.arccos(np.clip((np.trace(Rn.T @ T_gc[:3, :3]) - 1) / 2, -1, 1)))
print("extrinseca camara->gripper estimada: t(mm) =", np.round(T_gc[:3, 3], 1), "| anterior:", np.round(tn, 1), "| giro respecto a la anterior:", round(float(ang), 1), "deg")
json.dump(dict(R=T_gc[:3, :3].tolist(), t_mm=T_gc[:3, 3].tolist(), note="estimada con 1 foto (aprox.) el 2026-11-14"), open(ROOT / "reports/phase5_handeye/prior_extrinsic_charuco.json", "w"), indent=1)
