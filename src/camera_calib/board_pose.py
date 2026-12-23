#!/usr/bin/env python3
"""Mide la POSE REAL del tablero (desplazamiento, giro, escala) con la camara fija. Solo captura/analiza: NO toca el robot ni config.yaml.

  python camera_calib/board_pose.py [--device /dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._REDRAGON_Live_Camera_SN0001-video-index0] [--image archivo.png] [--out reports/phase5_camera]

Metodo (aproximacion plana, ~1-2 mm; sin intrinsecos):
  1. Detecta los marcadores ArUco del tablon (DICT_4X4_50, ids 0-3) y, con sus centros, asigna cada esquina a su esquina nominal.
  2. Homografia imagen -> plano del tablon (z ~ 0.5 mm) con esas esquinas (marco MUNDO: origen eje pan, +X derecha, +Y hacia el tablero).
  3. Detecta esquinas de casillas (Harris + subpixel), las pasa al mundo y ajusta (tx, ty, giro, escala) contra la rejilla nominal de
     7x7 esquinas interiores (casillas de 30 mm). Tolerante a oclusion (brazo encima): usa vecino mas cercano y recorte robusto.
  4. Guarda un solape (rejilla nominal azul / ajustada verde) y board_pose.json con el ajuste.
Supuestos: marcadores en su posicion nominal del MJCF; camara casi cenital; el tablero esta 10 mm sobre el plano de los marcadores
(el paralaje se absorbe en la escala; error residual esperable 1-2 mm hasta calibrar intrinsecos)."""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent.parent
# marcadores del MJCF (centro del cuadrado negro, mm) y asignacion de IDs verificada con la imagen (id1 cerca +X, id2/id3 lejos)
MARKERS = {0: (-147.5, 62.5), 1: (147.5, 62.5), 2: (147.5, 357.5), 3: (-147.5, 357.5)}
MARKER_HALF = 12.5
SQ, A1 = 30.0, np.array([-120.0, 90.0])          # casillas y esquina a1 nominal del tablero (mm)
BOARD_CENTER = A1 + 4 * SQ


def lock_camera(dev, exposure=300):
    cmds = ["focus_automatic_continuous=0", "focus_absolute=400", "white_balance_automatic=0", "white_balance_temperature=4600",
            "auto_exposure=1", "exposure_dynamic_framerate=0", f"exposure_time_absolute={exposure}", "gain=0"]
    for c in cmds:
        subprocess.run(["v4l2-ctl", "-d", dev, f"--set-ctrl={c}"], capture_output=True)


def grab(dev, n=8):
    try:
        import urllib.request, time
        fr = []
        for _ in range(4):
            b = urllib.request.urlopen("http://127.0.0.1:8766/fixed_raw.jpg", timeout=2).read(); fr.append(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)); time.sleep(0.06)
        return np.mean([f.astype(np.float32) for f in fr], axis=0).astype(np.uint8)      # servidor de camaras activo (camera_calib/servidor_camaras.py)
    except Exception: pass
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    for _ in range(25): cap.grab()
    fr = [f for ok, f in (cap.read() for _ in range(n)) if ok]
    cap.release()
    if not fr: raise SystemExit(f"sin imagen de {dev}")
    return np.mean([f.astype(np.float32) for f in fr], axis=0).astype(np.uint8)


def detect_markers(img):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); best = {}
    g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gam = (255.0 * (g0 / 255.0) ** 0.5).astype(np.uint8)                        # realza sombras (escena oscura)
    clahe = cv2.createCLAHE(3.0, (8, 8)).apply(g0)
    import itertools
    for g in (g0, gam, clahe, img.min(axis=2)):
        for win, poly in itertools.product((43, 75, 103), (0.03, 0.06, 0.1)):
            p = cv2.aruco.DetectorParameters(); p.minMarkerPerimeterRate = 0.01; p.adaptiveThreshWinSizeMax = win
            p.polygonalApproxAccuracyRate = poly; p.errorCorrectionRate = 0.8; p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            c, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(g)
            if ids is None: continue
            for i, q in zip(ids.flatten(), c):
                if int(i) in MARKERS: best.setdefault(int(i), q[0])
    return best


def marker_homography(found):
    """Afin con los centros -> asigna cada esquina a la esquina nominal mas cercana -> homografia con todas las esquinas."""
    if len(found) < 3: raise SystemExit(f"hacen falta >=3 marcadores, hay {len(found)}: {sorted(found)}")
    ids = sorted(found)
    img_c = np.array([found[i].mean(0) for i in ids], np.float32); wld_c = np.array([MARKERS[i] for i in ids], np.float32)
    A = cv2.getAffineTransform(img_c[:3], wld_c[:3]) if len(ids) == 3 else cv2.estimateAffine2D(img_c, wld_c)[0]
    src, dst = [], []
    for i in ids:
        cx, cy = MARKERS[i]; nominal = np.array([[cx + sx * MARKER_HALF, cy + sy * MARKER_HALF] for sx in (-1, 1) for sy in (-1, 1)])
        for pt in found[i]:
            w = A @ np.array([pt[0], pt[1], 1.0]); k = int(np.argmin(np.linalg.norm(nominal - w, axis=1)))
            src.append(pt); dst.append(nominal[k])
    src, dst = np.array(src, np.float32), np.array(dst, np.float32)
    H, _ = cv2.findHomography(src, dst, 0)
    res = np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1)
    return H, float(res.mean()), float(res.max()), ids


def board_corners(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(g, maxCorners=900, qualityLevel=0.015, minDistance=18, blockSize=9, useHarrisDetector=True, k=0.04)
    if pts is None: return np.zeros((0, 2), np.float32)
    pts = cv2.cornerSubPix(g, pts.astype(np.float32), (9, 9), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    return pts.reshape(-1, 2)


def fit_grid(world_pts):
    """Ajusta p' = s*R(th)*(p - c) + c + t sobre la rejilla nominal 7x7. Vecino mas cercano con radio decreciente y recorte robusto."""
    nom = np.array([[A1[0] + i * SQ, A1[1] + j * SQ] for i in range(1, 8) for j in range(1, 8)])
    th, s, t = 0.0, 1.0, np.zeros(2)
    def apply(p): c, sn = np.cos(th), np.sin(th); return s * (p - BOARD_CENTER) @ np.array([[c, sn], [-sn, c]]) + BOARD_CENTER + t
    for radius in (14, 10, 7, 5, 4, 3.5):
        pred = apply(nom); D = np.linalg.norm(world_pts[None] - pred[:, None], axis=2)
        j = D.argmin(1); d = D[np.arange(len(nom)), j]; ok = d < radius
        if ok.sum() < 10: continue
        # ajuste de similitud (Umeyama) nominal -> detectado, con los emparejados
        a, b = nom[ok], world_pts[j[ok]]; ma, mb = a.mean(0), b.mean(0); A0, B0 = a - ma, b - mb
        U, S, Vt = np.linalg.svd(B0.T @ A0); R = U @ Vt
        if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
        sc = S.sum() / (A0 ** 2).sum(); th = float(np.arctan2(R[1, 0], R[0, 0])); s = float(sc)
        t = mb - (s * (R @ (BOARD_CENTER - ma)) + 0) - BOARD_CENTER + (0 * ma)      # traslacion respecto al centro del tablero
        t = (mb - s * (R @ ma)) + s * (R @ BOARD_CENTER) - BOARD_CENTER
    pred = apply(nom); D = np.linalg.norm(world_pts[None] - pred[:, None], axis=2); j = D.argmin(1); d = D[np.arange(len(nom)), j]
    inl = d < 3.0
    return dict(theta_deg=float(np.degrees(th)), scale=float(s), tx_mm=float(t[0]), ty_mm=float(t[1]),
                inliers=int(inl.sum()), total=len(nom), rms_mm=float(np.sqrt((d[inl] ** 2).mean())) if inl.any() else None), apply, nom, inl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._REDRAGON_Live_Camera_SN0001-video-index0"); ap.add_argument("--image", default=None); ap.add_argument("--exposure", type=int, default=300)
    ap.add_argument("--out", default=str(HERE / "reports/phase5_camera"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.image: img = cv2.imread(a.image)
    else: lock_camera(a.device, a.exposure); time.sleep(0.8); img = grab(a.device)
    cv2.imwrite(str(out / "captura.png"), img)
    found = detect_markers(img); print("marcadores detectados:", sorted(found))
    H, mean_res, max_res, ids = marker_homography(found)
    print(f"homografia con ids {ids}: residuo de esquinas medio {mean_res:.2f} mm, max {max_res:.2f} mm")
    px = board_corners(img); wp = cv2.perspectiveTransform(px[None].astype(np.float32), H)[0]
    near = np.linalg.norm(wp - BOARD_CENTER, axis=1) < 150; wp = wp[near]
    print(f"esquinas candidatas en la zona del tablero: {len(wp)}")
    fit, apply, nom, inl = fit_grid(wp)
    print(f"\nTABLERO REAL respecto al nominal (marco mundo, mm):")
    print(f"  desplazamiento del centro : dx = {fit['tx_mm']:+.1f} mm, dy = {fit['ty_mm']:+.1f} mm")
    print(f"  giro                      : {fit['theta_deg']:+.2f} grados  (positivo = antihorario visto desde arriba)")
    print(f"  escala                    : {fit['scale']:.4f}  (>1: parece mas grande; incluye paralaje ~1.017 si la camara esta a ~60 cm)")
    print(f"  esquinas emparejadas      : {fit['inliers']}/{fit['total']}  (RMS {fit['rms_mm']} mm)")
    json.dump(dict(fit=fit, marker_ids=ids, homography_residual_mm=[mean_res, max_res], note="aproximacion plana sin intrinsecos"),
              open(out / "board_pose.json", "w"), indent=1)
    Hi = np.linalg.inv(H); vis = img.copy()
    for P, col in ((nom, (255, 120, 0)), (apply(nom), (0, 255, 0))):
        q = cv2.perspectiveTransform(P[None].astype(np.float32), Hi.astype(np.float32))[0]
        for x, y in q: cv2.circle(vis, (int(x), int(y)), 7, col, 2)
    for i in ids: cv2.polylines(vis, [found[i].astype(int)], True, (0, 255, 255), 2)
    cv2.imwrite(str(out / "solape.jpg"), cv2.resize(vis, (1280, 720)))
    print(f"\nguardado: {out/'board_pose.json'} y {out/'solape.jpg'} (azul = rejilla nominal del modelo, verde = ajustada)")


if __name__ == "__main__":
    main()
