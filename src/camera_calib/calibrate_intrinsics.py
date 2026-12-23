#!/usr/bin/env python3
"""FASE 1: calibracion de INTRINSECOS (K y distorsion D) de una camara con un patron ChArUco impreso. No toca el robot.

  # 1) hoja del patron (imprimir al 100 %):   python make_calibration_target.py
  # 2) calibrar la camara FIJA (auto-captura: mueve/inclina el patron frente a la camara, mano fuera cuando este quieto):
  python camera_calib/calibrate_intrinsics.py --name global --device /dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._REDRAGON_Live_Camera_SN0001-video-index0 --width 1920 --height 1080 --lock
  # 3) la camara de MUNECA:
  python camera_calib/calibrate_intrinsics.py --name wrist  --device /dev/v4l/by-id/usb-Arducam_Arducam_5MP_USB_Camera_YL20240927V0-video-index0 --width 1280 --height 720
  # prueba del codigo con imagenes sinteticas (sin camara):
  python camera_calib/calibrate_intrinsics.py --selftest

Acepta una vista cuando: >= 15 esquinas ChArUco, imagen nitida, patron QUIETO, y pose distinta de las ya aceptadas (posicion/escala/inclinacion).
Resultado: camera_calib/intrinsics_<name>.yaml (K, D, resolucion, error de reproyeccion, fecha, nº de vistas). Descarta vistas atipicas y recalibra.
Solo vale para la RESOLUCION y el ENFOQUE usados: si cambias foco/zoom/resolucion hay que repetir."""
import argparse, datetime, json, subprocess, sys, time
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
COLS, ROWS, SQUARE_M, MARKER_M = 6, 8, 0.030, 0.022
DICT = cv2.aruco.DICT_5X5_100                      # distinto de DICT_4X4_50 (marcadores del tablon): no se mezclan ids


def make_board():
    return cv2.aruco.CharucoBoard((COLS, ROWS), SQUARE_M, MARKER_M, cv2.aruco.getPredefinedDictionary(DICT))


def lock_camera(dev, exposure=300):
    for c in ["focus_automatic_continuous=0", "focus_absolute=400", "white_balance_automatic=0", "white_balance_temperature=4600",
              "auto_exposure=1", "exposure_dynamic_framerate=0", f"exposure_time_absolute={exposure}", "gain=0"]:
        subprocess.run(["v4l2-ctl", "-d", dev, f"--set-ctrl={c}"], capture_output=True)


def pose_signature(corners, size):
    """descriptor de la vista: centro, escala y orientacion del patron en la imagen (para exigir variedad)."""
    c = corners.reshape(-1, 2); ctr = c.mean(0) / np.array(size); sc = np.sqrt(np.linalg.det(np.cov(c.T)) + 1e-9) / (size[0] * size[1]) ** 0.5
    u, s, vt = np.linalg.svd(c - c.mean(0)); ang = np.arctan2(vt[0, 1], vt[0, 0]); return np.array([ctr[0], ctr[1], sc * 4, s[1] / (s[0] + 1e-9), ang / np.pi])


def calibrate(obj_list, img_list, size):
    flags = cv2.CALIB_FIX_K3          # k1,k2 + tangenciales: estable con ~20 vistas; k3 sobreajusta con pocas
    rms, K, D, rv, tv = cv2.calibrateCamera(obj_list, img_list, size, None, None, flags=flags)
    per = []
    for o, i, r, t in zip(obj_list, img_list, rv, tv):
        p, _ = cv2.projectPoints(o, r, t, K, D); per.append(float(np.sqrt(np.mean((p.reshape(-1, 2) - i.reshape(-1, 2)) ** 2))))
    return rms, K, D, np.array(per)


def solve(obj_list, img_list, size):
    rms, K, D, per = calibrate(obj_list, img_list, size)
    keep = per < max(2.0 * np.median(per), 0.6)            # descarta vistas atipicas
    if keep.sum() >= 8 and (~keep).any():
        obj_list = [o for o, k in zip(obj_list, keep) if k]; img_list = [i for i, k in zip(img_list, keep) if k]
        rms, K, D, per = calibrate(obj_list, img_list, size)
    return rms, K, D, per, len(obj_list)


def save(path, name, device, size, K, D, rms, per, n):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    fs.write("name", name); fs.write("device", device); fs.write("width", size[0]); fs.write("height", size[1])
    fs.write("K", K); fs.write("D", D); fs.write("rms_reprojection_px", float(rms)); fs.write("views", n)
    fs.write("per_view_rms_px", per); fs.write("date", datetime.datetime.now().isoformat(timespec="seconds"))
    fs.write("pattern", f"ChArUco {COLS}x{ROWS} square {SQUARE_M} m marker {MARKER_M} m dict DICT_5X5_100"); fs.release()


def report(K, D, rms, per, n, size):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    fov = np.degrees(2 * np.arctan(size[0] / (2 * fx)))
    print(f"\nCALIBRACION ({n} vistas)  error de reproyeccion RMS = {rms:.3f} px  (por vista: min {per.min():.2f}, max {per.max():.2f})")
    print(f"  K: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}   (centro de imagen {size[0]/2:.0f},{size[1]/2:.0f})   FOV horizontal ~ {fov:.0f} deg")
    print("  D (k1,k2,p1,p2,k3):", np.round(D.ravel(), 4))
    print("  CALIDAD:", "BUENA (<0.5 px)" if rms < 0.5 else "ACEPTABLE (0.5-1 px)" if rms < 1.0 else "MALA (>1 px): repite con mas variedad de poses / patron plano")


def capture(args):
    board = make_board(); det = cv2.aruco.CharucoDetector(board)
    if args.lock: lock_camera(args.device, args.exposure); time.sleep(0.8)
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    for _ in range(20): cap.grab()
    size = None; sigs, objs, imgs, prev = [], [], [], None; t0 = time.time(); last_msg = 0
    print(f"Auto-captura de {args.n} vistas ({args.timeout:.0f} s max). Muestra el patron en posiciones, distancias e inclinaciones DISTINTAS; deja quieto al elegir.")
    while len(objs) < args.n and time.time() - t0 < args.timeout:
        ok, img = cap.read()
        if not ok: continue
        size = (img.shape[1], img.shape[0]); g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cc, ci, mc, mi = det.detectBoard(g)
        quiet = False                       # quietud medida con las ESQUINAS del patron (el ruido del sensor hace inutil comparar pixeles)
        if cc is not None and prev is not None and len(cc) >= 15:
            pc, pid = prev
            a_ = {int(k): p for k, p in zip(ci.ravel(), cc.reshape(-1, 2))}; b_ = {int(k): p for k, p in zip(pid.ravel(), pc.reshape(-1, 2))}
            common = sorted(set(a_) & set(b_))
            if len(common) >= 12:
                dd = np.array([np.linalg.norm(a_[k] - b_[k]) for k in common]); quiet = float(np.median(dd)) < 0.8 and float(dd.max()) < 3.0
        prev = (cc, ci) if cc is not None else None
        if cc is None or len(cc) < 15 or not quiet:
            if time.time() - last_msg > 4: print(f"  esperando... aceptadas {len(objs)}/{args.n}" + ("" if cc is None else f" (esquinas visibles {len(cc)})")); last_msg = time.time()
            continue
        if cv2.Laplacian(g, cv2.CV_64F).var() < 30: continue                                  # borrosa
        s = pose_signature(cc, size)
        if sigs and min(np.abs(s - x).max() for x in sigs) < 0.06: continue                   # pose parecida a una aceptada
        o, i = board.matchImagePoints(cc, ci)
        if o is None or len(o) < 15: continue
        objs.append(o.astype(np.float32)); imgs.append(i.astype(np.float32)); sigs.append(s)
        cv2.imwrite(str(HERE / f"captura_intr_{args.name}_{len(objs):02d}.jpg"), img)
        print(f"  ACEPTADA {len(objs)}/{args.n}  ({len(cc)} esquinas)"); time.sleep(0.6)
    cap.release()
    if len(objs) < 8: raise SystemExit(f"solo {len(objs)} vistas validas: insuficiente (minimo 8). Repite.")
    return objs, imgs, size


def selftest():
    board = make_board(); pxmm = 8.0
    bimg = board.generateImage((int(COLS * SQUARE_M * 1000 * pxmm), int(ROWS * SQUARE_M * 1000 * pxmm)), marginSize=0, borderBits=1)
    W, H, f = 1920, 1080, 1400.0; K0 = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]]); rng = np.random.default_rng(3)
    det = cv2.aruco.CharucoDetector(board); objs, imgs = [], []
    S = np.diag([1 / pxmm / 1000, 1 / pxmm / 1000, 1.0])             # px del patron -> metros
    for k in range(24):
        rv = rng.normal(0, 0.28, 3); R, _ = cv2.Rodrigues(rv)
        t = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.03, 0.03), rng.uniform(0.40, 0.65)]) - R @ np.array([COLS * SQUARE_M / 2, ROWS * SQUARE_M / 2, 0])
        Hm = K0 @ np.column_stack([R[:, 0], R[:, 1], t]) @ S                  # el patron queda CENTRADO en la imagen
        c = np.array([[0, 0, 1], [bimg.shape[1], 0, 1], [bimg.shape[1], bimg.shape[0], 1], [0, bimg.shape[0], 1]], float).T; pr = Hm @ c; pr = pr[:2] / pr[2]
        if pr.min() < 0 or pr[0].max() > W or pr[1].max() > H: continue
        img = cv2.warpPerspective(bimg, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=255); img = cv2.GaussianBlur(img, (3, 3), 0.8)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
        cc, ci, _, _ = det.detectBoard(img)
        if cc is None or len(cc) < 15: continue
        o, i = board.matchImagePoints(cc, ci); objs.append(o.astype(np.float32)); imgs.append(i.astype(np.float32))
    print(f"vistas sinteticas validas: {len(objs)}")
    rms, K, D, per, n = solve(objs, imgs, (W, H)); report(K, D, rms, per, n, (W, H))
    err = abs(K[0, 0] - f) / f * 100
    print(f"SELFTEST: fx recuperado {K[0,0]:.1f} (real {f}) error {err:.2f} % ->", "OK" if err < 0.5 and rms < 0.5 and len(objs) >= 15 else "FALLO")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="global"); ap.add_argument("--device", default="/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._REDRAGON_Live_Camera_SN0001-video-index0")
    ap.add_argument("--width", type=int, default=1920); ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--timeout", type=float, default=240)
    ap.add_argument("--lock", action="store_true", help="fija foco/exposicion/balance en manual (recomendado para la camara fija)")
    ap.add_argument("--exposure", type=int, default=600); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cols", type=int, default=None); ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--square", type=float, default=None, help="lado de casilla del patron en METROS (p. ej. 0.015)")
    ap.add_argument("--marker", type=float, default=None, help="lado del marcador ArUco en METROS (p. ej. 0.011)")
    a = ap.parse_args()
    global COLS, ROWS, SQUARE_M, MARKER_M
    COLS, ROWS = a.cols or COLS, a.rows or ROWS; SQUARE_M, MARKER_M = a.square or SQUARE_M, a.marker or MARKER_M
    sys.stdout.reconfigure(line_buffering=True)          # mensajes inmediatos aunque no haya terminal
    if a.selftest: return selftest()
    objs, imgs, size = capture(a)
    rms, K, D, per, n = solve(objs, imgs, size); report(K, D, rms, per, n, size)
    out = HERE.parents[1] / "calibration" / f"intrinsics_{a.name}.yaml"; save(out, a.name, a.device, size, K, D, rms, per, n); print("guardado:", out)


if __name__ == "__main__":
    main()
