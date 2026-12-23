#!/usr/bin/env python3
"""FASE 2: localiza la camara fija respecto a la PLATAFORMA con los ArUco (PnP 3D, usando K y D calibrados) y re-mide el TABLERO elevado.
No toca el robot. Marco 'platform' = marco MUNDO del modelo (origen eje pan, +X derecha, +Y hacia el tablero, +Z arriba, mm).
  python3 camera_calib/localize_platform.py [--image captura.png] [--out reports/phase5_camera_pnp] [--exposure 600]
Pasos: detecta ids 0-3 -> asigna cada esquina a su esquina nominal -> solvePnP (IPPE + refinado LM) con K,D -> error de reproyeccion por marcador ->
pose de la camara (posicion y inclinacion) -> esquinas de casillas (Harris) -> rayo-plano z=10 mm -> ajuste de rejilla (tx,ty,giro,ESCALA).
La escala del tablero ya NO incluye paralaje ni distorsion: ~1.000 significa casillas de 30.0 mm."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board_pose import detect_markers, grab, lock_camera, board_corners, fit_grid, MARKERS, MARKER_HALF, BOARD_CENTER, A1, SQ

HERE = Path(__file__).resolve().parent
MARKER_Z = 0.5          # mm: plano impreso de los marcadores sobre el tablon
BOARD_Z = 10.0          # mm: cara superior del tablero


def load_intrinsics(name="global"):
    fs = cv2.FileStorage(str(HERE.parents[1] / "calibration" / f"intrinsics_{name}.yaml"), cv2.FILE_STORAGE_READ)
    K, D = fs.getNode("K").mat(), fs.getNode("D").mat(); size = (int(fs.getNode("width").real()), int(fs.getNode("height").real()))
    rms = fs.getNode("rms_reprojection_px").real(); fs.release(); return K, D, size, rms


def assign_corners(found, K, D):
    """esquinas -> esquina nominal (en mm, z=MARKER_Z), usando un afin aproximado desde los centros (sin distorsion)."""
    ids = sorted(found)
    und = {i: cv2.undistortPoints(found[i].reshape(-1, 1, 2).astype(np.float32), K, D, P=K).reshape(-1, 2) for i in ids}
    img_c = np.array([und[i].mean(0) for i in ids], np.float32); wld_c = np.array([MARKERS[i] for i in ids], np.float32)
    A = cv2.getAffineTransform(img_c[:3], wld_c[:3]) if len(ids) == 3 else cv2.estimateAffine2D(img_c, wld_c)[0]
    obj, img, tag = [], [], []
    for i in ids:
        cx, cy = MARKERS[i]; nominal = np.array([[cx + sx * MARKER_HALF, cy + sy * MARKER_HALF] for sx in (-1, 1) for sy in (-1, 1)])
        used = set()
        for pt_raw, pt_u in zip(found[i], und[i]):
            w = A @ np.array([pt_u[0], pt_u[1], 1.0]); k = int(np.argmin(np.linalg.norm(nominal - w, axis=1)))
            if k in used: raise SystemExit(f"marcador {i}: dos esquinas asignadas a la misma esquina nominal; revisa la deteccion")
            used.add(k); obj.append([nominal[k][0], nominal[k][1], MARKER_Z]); img.append(pt_raw); tag.append(i)
    return np.array(obj, np.float64), np.array(img, np.float64), np.array(tag)


def solve_pose(obj, img, K, D):
    """PnP iterativo con VARIOS arranques (camara sobre el tablero mirando hacia abajo, distintos giros): IPPE da soluciones espejo falsas
    con la camara casi cenital. Se queda con la de menor error de reproyeccion que deje la camara por ENCIMA del plano mirando hacia abajo."""
    best = None
    for yaw in np.radians(np.arange(-180, 180, 30)):
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]); R0 = np.diag([1, -1, -1.0]) @ Rz
        rv0, _ = cv2.Rodrigues(R0); tv0 = -R0 @ np.array([0, 210, 400.0])
        ok, rv, tv = cv2.solvePnP(obj, img, K, D, rvec=rv0.copy(), tvec=tv0.reshape(3, 1).copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok: continue
        R, _ = cv2.Rodrigues(rv); C = (-R.T @ tv).ravel(); down = -(R.T @ np.array([0, 0, 1.0]))[2]
        proj, _ = cv2.projectPoints(obj, rv, tv, K, D); e = float(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean())
        if C[2] > 50 and down > 0.5 and (best is None or e < best[0]): best = (e, rv, tv)
    if best is None: raise SystemExit("PnP: ninguna solucion valida (camara por encima del plano mirando hacia abajo)")
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, D, best[1], best[2])
    proj, _ = cv2.projectPoints(obj, rv, tv, K, D); err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    return rv, tv, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._REDRAGON_Live_Camera_SN0001-video-index0"); ap.add_argument("--image", default=None); ap.add_argument("--exposure", type=int, default=600)
    ap.add_argument("--out", default=str(HERE.parent / "reports/phase5_camera_pnp"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    K, D, size, rms_k = load_intrinsics("global"); print(f"intrinsecos global: fx={K[0,0]:.0f} cx={K[0,2]:.0f} cy={K[1,2]:.0f}  (calibracion RMS {rms_k:.3f} px, {size[0]}x{size[1]})")
    if a.image: img = cv2.imread(a.image)
    else: lock_camera(a.device, a.exposure); time.sleep(0.8); img = grab(a.device)
    if (img.shape[1], img.shape[0]) != size: raise SystemExit(f"resolucion {img.shape[1]}x{img.shape[0]} != la calibrada {size}")
    cv2.imwrite(str(out / "captura.png"), img)
    found = detect_markers(img); print("marcadores detectados:", sorted(found))
    if len(found) < 3: raise SystemExit("hacen falta >= 3 marcadores")
    obj, imgp, tag = assign_corners(found, K, D); rv, tv, err = solve_pose(obj, imgp, K, D)
    R, _ = cv2.Rodrigues(rv); C = (-R.T @ tv).ravel(); axis_w = R.T @ np.array([0, 0, 1.0])
    tilt = float(np.degrees(np.arccos(np.clip(-axis_w[2], -1, 1))))
    print(f"\nPnP de {len(obj)} esquinas ({len(found)} marcadores): error de reproyeccion medio {err.mean():.2f} px, max {err.max():.2f} px")
    for i in sorted(found): print(f"   marcador {i}: {err[tag == i].mean():.2f} px")
    print(f"CAMARA respecto a la plataforma (mm): posicion X={C[0]:+.0f}  Y={C[1]:+.0f}  Z={C[2]:.0f} (altura sobre el tablon) | eje optico a {tilt:.1f} deg de la vertical")
    # esquinas de casillas -> rayo -> plano z = BOARD_Z
    px = board_corners(img).astype(np.float64)
    nrm = cv2.undistortPoints(px.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    dirs = (R.T @ np.column_stack([nrm, np.ones(len(nrm))]).T).T
    s = (BOARD_Z - C[2]) / dirs[:, 2]; wp = C + dirs * s[:, None]
    wp = wp[np.linalg.norm(wp[:, :2] - BOARD_CENTER, axis=1) < 150][:, :2]
    fit, apply, nom, inl = fit_grid(wp)
    print(f"\nTABLERO REAL (cara superior z={BOARD_Z:.0f} mm) respecto al nominal:  esquinas emparejadas {fit['inliers']}/{fit['total']}, RMS {fit['rms_mm']:.2f} mm")
    print(f"  desplazamiento del centro: dx = {fit['tx_mm']:+.1f} mm, dy = {fit['ty_mm']:+.1f} mm")
    print(f"  giro: {fit['theta_deg']:+.2f} deg   |   escala: {fit['scale']:.4f}  ->  casillas de {SQ*fit['scale']:.2f} mm")
    json.dump(dict(camera_position_mm=C.tolist(), camera_tilt_deg=tilt, pnp_reproj_px=[float(err.mean()), float(err.max())], board=fit,
                   marker_ids=sorted(found), rvec=rv.ravel().tolist(), tvec_mm=tv.ravel().tolist()), open(out / "localizacion.json", "w"), indent=1)
    vis = img.copy()
    for P, z, col in ((nom, BOARD_Z, (255, 120, 0)), (apply(nom), BOARD_Z, (0, 255, 0))):
        q, _ = cv2.projectPoints(np.column_stack([P, np.full(len(P), z)]).astype(np.float64), rv, tv, K, D)
        for x, y in q.reshape(-1, 2): cv2.circle(vis, (int(x), int(y)), 7, col, 2)
    q, _ = cv2.projectPoints(obj, rv, tv, K, D)
    for p, r in zip(q.reshape(-1, 2), imgp): cv2.circle(vis, (int(p[0]), int(p[1])), 5, (0, 255, 255), 2); cv2.circle(vis, (int(r[0]), int(r[1])), 3, (0, 0, 255), -1)
    cv2.imwrite(str(out / "solape.jpg"), cv2.resize(vis, (1280, 720)))
    print(f"\nguardado en {out}: localizacion.json, solape.jpg (azul = rejilla nominal, verde = ajustada; amarillo = marcadores reproyectados, rojo = detectados)")


if __name__ == "__main__":
    main()
