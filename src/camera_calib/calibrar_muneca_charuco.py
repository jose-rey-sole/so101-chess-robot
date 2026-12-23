#!/usr/bin/env python3
"""Evalua y (opcionalmente) recalibra los INTRINSECOS de la camara de muneca con fotos del ChArUco 15x10 (reports/phase5_handeye/charuco_tablero.json).
Por defecto SOLO evalua: error de reproyeccion por imagen con los intrinsecos actuales y con los recalibrados (validacion cruzada: se calibra sin la imagen i y se mide en la i).
Aviso: el enfoque-distancia focal y la distorsion se estiman mal con vistas todas parecidas; solo se adopta el resultado si mejora en validacion cruzada y sigue cerca del valor actual.
  ./py.sh camera_calib/calibrar_muneca_charuco.py reports/calib_punta/h8.jpg reports/calib_punta/a6.jpg ...  [--guardar]"""
import sys, json, argparse
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
import calibrate_intrinsics as ci
from localize_platform import load_intrinsics
ap = argparse.ArgumentParser(); ap.add_argument("imgs", nargs="+"); ap.add_argument("--guardar", action="store_true"); ap.add_argument("--min_corners", type=int, default=12); a = ap.parse_args()
rj = json.load(open(ROOT / "reports/phase5_handeye/charuco_tablero.json")); ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = rj["square_m"], rj["marker_m"], rj["cols"], rj["rows"]; board = ci.make_board(); det = cv2.aruco.CharucoDetector(board)
K0, D0, size, _ = load_intrinsics("wrist"); W, Hh = 1280, 720; data = []
allids = board.getIds().ravel().tolist(); objs = board.getObjPoints(); dd = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
for f in a.imgs:
    im = cv2.imread(f)
    if im is None: continue
    p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; p.adaptiveThreshWinSizeMax = 53; p.minMarkerPerimeterRate = 0.02
    c, ids, _ = cv2.aruco.ArucoDetector(dd, p).detectMarkers(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) < 4: print(f"{Path(f).name}: {0 if ids is None else len(ids)} marcadores -> descartada"); continue
    P = np.vstack([np.array(objs[allids.index(int(i))]).reshape(4, 3) for i in ids.ravel() if int(i) in allids]).astype(np.float32); Q = np.vstack([q.reshape(4, 2) for i, q in zip(ids.ravel(), c) if int(i) in allids]).astype(np.float32)
    ok, rv, tv, inl = cv2.solvePnPRansac(P, Q, K0, D0, flags=cv2.SOLVEPNP_IPPE, reprojectionError=4.0, iterationsCount=200)                    # quita marcadores mal detectados (p. ej. tapados por un pad)
    if not ok or inl is None or len(inl) < 16: print(f"{Path(f).name}: PnP inconsistente -> descartada"); continue
    inl = inl.ravel(); data.append((Path(f).name, P[inl], Q[inl]))
print(f"{len(data)} imagenes usables, {sum(len(d[1]) for d in data)} esquinas")
def err_con(K, D, obj, imgp):
    ok, rv, tv = cv2.solvePnP(obj, imgp, K, D, flags=cv2.SOLVEPNP_ITERATIVE); return float(np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, D)[0].reshape(-1, 2) - imgp, axis=1).mean())
def calib(idx):
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    r, K, D, _, _ = cv2.calibrateCamera([data[i][1] for i in idx], [data[i][2] for i in idx], (W, Hh), K0.copy(), D0.copy(), flags=flags); return K, D, r
print("error de reproyeccion medio (px) por imagen: intrinsecos ACTUALES | recalibrados SIN esa imagen (validacion cruzada)")
e0, e1 = [], []
for i in range(len(data)):
    Kc, Dc, _ = calib([j for j in range(len(data)) if j != i]); a0 = err_con(K0, D0, data[i][1], data[i][2]); a1 = err_con(Kc, Dc, data[i][1], data[i][2]); e0.append(a0); e1.append(a1); print(f"  {data[i][0]:10s} {a0:5.2f} | {a1:5.2f}")
print(f"MEDIA: actuales {np.mean(e0):.2f} px | recalibrados (CV) {np.mean(e1):.2f} px")
K, D, r = calib(list(range(len(data)))); print(f"calibracion con todas: RMS {r:.2f} px | fx=fy {K[0,0]:.1f} (actual {K0[0,0]:.1f}) | cx,cy ({K[0,2]:.1f},{K[1,2]:.1f}) (actual ({K0[0,2]:.1f},{K0[1,2]:.1f})) | dist {np.round(D.ravel()[:5],4)} (actual {np.round(D0.ravel()[:5],4)})")
if a.guardar:
    import shutil; p = ROOT.parent / "calibration/intrinsics_wrist.yaml"; shutil.copy(p, str(p) + ".antes_charuco_15x10")
    fs = cv2.FileStorage(str(p), cv2.FILE_STORAGE_WRITE); fs.write("name", "wrist"); fs.write("width", W); fs.write("height", Hh); fs.write("K", K); fs.write("D", D); fs.write("pattern", "ChArUco 15x10 square 0.017 m marker 0.0125 m dict DICT_5X5_100 (recalibrado en sitio 2026-11-15)"); fs.release(); print("guardado", p)
