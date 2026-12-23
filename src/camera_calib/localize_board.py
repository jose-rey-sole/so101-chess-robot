#!/usr/bin/env python3
"""Localiza la camara FIJA respecto al TABLERO (marco mundo nominal del modelo) usando las 49 esquinas interiores del damero (PnP con K,D),
y escribe reports/phase5_camera_pnp/localizacion.json (mismo formato que localize_platform.py: lo usa live_view.py).
  ./py.sh camera_calib/localize_board.py [--image captura.png]
Requiere el damero ENTERO y sin objetos encima (brazo fuera). Los marcadores ArUco detectados (ids 2,3...) sirven para elegir la orientacion correcta
entre las 4 posibles y como comprobacion independiente (error de reproyeccion de sus esquinas). Marco: origen eje pan, +X derecha, +Y hacia el tablero, mm,
cara superior del tablero z = 10 mm. Esquinas interiores en x = -90..90, y = 120..300 (paso 30), con el tablero nominal (a1 en (-120,90))."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from board_pose import detect_markers, grab, lock_camera
from localize_platform import load_intrinsics, assign_corners
import cameras

TOP = 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cameras.FIXED_DEV); ap.add_argument("--image", default=None); ap.add_argument("--exposure", type=int, default=600)
    ap.add_argument("--out", default=str(HERE.parent / "reports/phase5_camera_pnp"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    K, D, size, _ = load_intrinsics("global")
    if a.image: img = cv2.imread(a.image)
    else: lock_camera(a.device, a.exposure); time.sleep(0.8); img = grab(a.device)
    cv2.imwrite(str(out / "captura.png"), img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    from board_pose import MARKERS, MARKER_HALF
    found = detect_markers(img); print("marcadores detectados:", sorted(found))
    if len(found) < 2: raise SystemExit("hacen falta al menos 2 marcadores para la pose inicial")
    ids = sorted(found); und = {i: cv2.undistortPoints(found[i].reshape(-1, 1, 2).astype(np.float32), K, D, P=K).reshape(-1, 2) for i in ids}
    FLIP = np.array([-1.0, 1.0])        # la imagen cenital es un ESPEJO del mundo (derecha de la imagen = -X): se refleja u antes de la similitud
    A, _ = cv2.estimateAffinePartial2D(np.array([und[i].mean(0) * FLIP for i in ids], np.float32), np.array([MARKERS[i] for i in ids], np.float32))
    mo, mi = [], []
    for i in ids:
        cx, cy = MARKERS[i]; nom = np.array([[cx + sx * MARKER_HALF, cy + sy * MARKER_HALF] for sx in (-1, 1) for sy in (-1, 1)])
        for raw_pt, u_pt in zip(found[i], und[i]):
            w = A @ np.array([-u_pt[0], u_pt[1], 1.0]); kk = int(np.argmin(np.linalg.norm(nom - w, axis=1))); mo.append([nom[kk][0], nom[kk][1], 0.5]); mi.append(raw_pt)
    mo, mi = np.array(mo, np.float64), np.array(mi, np.float64)
    def reproj(P, Q, rv, tv):
        pr, _ = cv2.projectPoints(P, rv, tv, K, D); return np.linalg.norm(pr.reshape(-1, 2) - Q, axis=1)
    best = None
    for yaw in np.radians(np.arange(-180, 180, 20)):
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]); R0 = np.diag([1, -1, -1.0]) @ Rz
        for h in (400.0, 480.0, 560.0):
            rv0, _ = cv2.Rodrigues(R0); tv0 = -R0 @ np.array([0, 210, h])
            okp, rv, tv = cv2.solvePnP(mo, mi, K, D, rvec=rv0.copy(), tvec=tv0.reshape(3, 1).copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            if not okp: continue
            R, _ = cv2.Rodrigues(rv); C = (-R.T @ tv).ravel(); tl = np.degrees(np.arccos(np.clip(-(R.T @ np.array([0, 0, 1.0]))[2], -1, 1)))
            e = float(reproj(mo, mi, rv, tv).mean())
            if 300 < C[2] < 700 and tl < 15 and (best is None or e < best[0]): best = (e, rv, tv)
    if best is None: raise SystemExit("pose inicial por marcadores sin solucion plausible (camara arriba, inclinacion < 15 deg)")
    e0, rv, tv = best; print(f"pose inicial con marcadores {ids}: error {e0:.1f} px")
    grid = np.array([[-90 + 30 * i, 120 + 30 * j, TOP] for j in range(7) for i in range(7)], np.float64)
    cand = cv2.goodFeaturesToTrack(gray, maxCorners=700, qualityLevel=0.01, minDistance=22, blockSize=9, useHarrisDetector=True, k=0.04)
    cand = cv2.cornerSubPix(gray, cand.astype(np.float32), (9, 9), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)).reshape(-1, 2).astype(np.float64)
    used = None
    for radius in (60, 40, 28, 20, 14, 10, 8):
        pr, _ = cv2.projectPoints(grid, rv, tv, K, D); pr = pr.reshape(-1, 2)
        Dm = np.linalg.norm(cand[None] - pr[:, None], axis=2); jn = Dm.argmin(1); dn = Dm[np.arange(len(grid)), jn]; okm = dn < radius
        uniq = np.zeros(len(grid), bool)
        for jj in np.unique(jn[okm]):
            idx = np.where(okm & (jn == jj))[0]; uniq[idx[np.argmin(dn[idx])]] = True
        okm = okm & uniq
        if okm.sum() < 12: print(f"   radio {radius}: solo {okm.sum()} emparejadas, paro el refinado"); break
        P, Q = grid[okm], cand[jn[okm]]
        okp, rv2, tv2, inl = cv2.solvePnPRansac(P, Q, K, D, rvec=rv.copy(), tvec=tv.copy(), useExtrinsicGuess=True, reprojectionError=max(3.0, radius / 3), iterationsCount=300, flags=cv2.SOLVEPNP_ITERATIVE)
        if not okp or inl is None or len(inl) < 10: break
        rv, tv = cv2.solvePnPRefineLM(P[inl.ravel()], Q[inl.ravel()], K, D, rv2, tv2); used = (int(len(inl)), P[inl.ravel()], Q[inl.ravel()])
    if used is None: raise SystemExit("el refinado con el tablero no convergio")
    e = float(reproj(used[1], used[2], rv, tv).mean()); me = float(reproj(mo, mi, rv, tv).mean()); print(f"refinado con {used[0]} esquinas del tablero: error {e:.2f} px | marcadores {ids}: {me:.2f} px")
    corners = used[2]; C = (-cv2.Rodrigues(rv)[0].T @ tv).ravel()
    R, _ = cv2.Rodrigues(rv); tilt = float(np.degrees(np.arccos(np.clip(-(R.T @ np.array([0, 0, 1.0]))[2], -1, 1))))
    print(f"CAMARA FIJA respecto al tablero (mm): X={C[0]:+.0f} Y={C[1]:+.0f} Z={C[2]:.0f} | eje optico a {tilt:.1f} deg de la vertical")
    if e > 2.0: raise SystemExit("error de reproyeccion del damero alto: no guardo la localizacion")
    json.dump(dict(camera_position_mm=C.tolist(), camera_tilt_deg=tilt, pnp_reproj_px=[e, e], source="marcadores + esquinas del tablero", marker_check_px=me,
                   marker_ids=sorted(found), rvec=rv.ravel().tolist(), tvec_mm=tv.ravel().tolist()), open(out / "localizacion.json", "w"), indent=1)
    vis = img.copy()
    q, _ = cv2.projectPoints(grid, rv, tv, K, D)
    for x, y in q.reshape(-1, 2): cv2.circle(vis, (int(x), int(y)), 7, (0, 255, 0), 2)
    for x, y in corners: cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1)
    cv2.imwrite(str(out / "solape.jpg"), cv2.resize(vis, (1280, 720))); print("guardado: localizacion.json y solape.jpg (verde = proyeccion del modelo, rojo = esquinas detectadas)")


if __name__ == "__main__":
    main()
