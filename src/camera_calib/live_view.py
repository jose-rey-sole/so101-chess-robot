#!/usr/bin/env python3
"""VISOR EN VIVO de las DOS camaras en el navegador: http://127.0.0.1:8765   (no toca el bus ni mueve nada)

  cd src && ./py.sh camera_calib/live_view.py          # Ctrl+C para cerrar

IZQUIERDA - camara FIJA (Redragon, /dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._REDRAGON_Live_Camera_SN0001-video-index0): rejilla nominal (azul), objetivo (verde) y TCP segun encoders (rojo, con estela),
            proyectados con K, D y la pose PnP de reports/phase5_camera_pnp/localizacion.json.
DERECHA   - camara de MUNECA (Arducam, /dev/v4l/by-id/usb-Arducam_Arducam_5MP_USB_Camera_YL20240927V0-video-index0): puntas de los pads (rojo, segmentadas por color), su punto medio (cruz amarilla)
            y esquinas del damero detectadas (cian). Enfoque fijo y exposicion automatica (esta camara no admite manual).
Si mueves la camara fija hay que repetir camera_calib/localize_platform.py."""
import argparse, json, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(HERE))
from so101_kin import load_config
from chess_board import Board
from board_pose import lock_camera
from localize_platform import load_intrinsics

STATUS = ROOT / "reports" / "live_status.json"
LOC = ROOT / "reports" / "phase5_camera_pnp" / "localizacion.json"
latest = {"jpg": None, "wrist_raw": None, "fixed_raw": None}; lock = threading.Lock()


class Cam(threading.Thread):
    """lee una camara en su hilo y guarda el ultimo fotograma (el visor nunca espera a la camara)."""
    def __init__(self, dev, w, h):
        super().__init__(daemon=True); self.dev, self.w, self.h, self.frame, self.ok = dev, w, h, None, False
    def run(self):
        cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2); cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
        while True:
            ok, f = cap.read()
            if ok: self.frame, self.ok = f, True
            else: time.sleep(0.05)


def proj(P, rv, tv, K, D):
    q, _ = cv2.projectPoints(np.asarray(P, np.float64).reshape(-1, 3), rv, tv, K, D); return q.reshape(-1, 2)


def read_status():
    try:
        d = json.loads(STATUS.read_text()); d["age"] = time.time() - d["ts"]; return d
    except Exception:
        return None


def red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # pads: H~174, S>=198, V>=248 (muy brillantes). La mesa tiene el mismo tono pero S 154-179 y V 144-172 -> se separa por S y V.
    m = cv2.inRange(hsv, (165, 155, 225), (179, 255, 255)) | cv2.inRange(hsv, (0, 155, 225), (6, 255, 255))   # pads: S>=169,V>=247 | mesa: S<=146,V<=171 (exposicion automatica: margen a ambos lados)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def wrist_overlay(img):
    """puntas de los pads (2 blobs rojos mas grandes; punta = punto mas bajo de cada blob), punto medio y esquinas del damero."""
    m = red_mask(img); cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted([c for c in cnts if cv2.contourArea(c) > 1500], key=cv2.contourArea, reverse=True)[:2]
    tips = []
    for c in cnts:
        p = c[c[:, 0, 1].argmax()][0]; tips.append(p); cv2.drawContours(img, [c], -1, (0, 0, 255), 2); cv2.circle(img, tuple(int(v) for v in p), 9, (0, 0, 255), -1)
    info = "pads: no se ven"
    if len(tips) == 2:
        mid = ((tips[0].astype(float) + tips[1].astype(float)) / 2).astype(int); gap = float(np.linalg.norm(tips[0] - tips[1]))
        cv2.line(img, tuple(int(v) for v in tips[0]), tuple(int(v) for v in tips[1]), (0, 255, 255), 2)
        cv2.drawMarker(img, tuple(int(v) for v in mid), (0, 255, 255), cv2.MARKER_CROSS, 40, 3); info = f"punto medio pads px=({mid[0]},{mid[1]}) separacion={gap:.0f}px"
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); excl = cv2.dilate(m, np.ones((25, 25), np.uint8))
    pts = cv2.goodFeaturesToTrack(g, maxCorners=120, qualityLevel=0.06, minDistance=30, blockSize=9, useHarrisDetector=True, k=0.04, mask=255 - excl)
    n = 0
    if pts is not None:
        pts = cv2.cornerSubPix(g, pts.astype(np.float32), (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.02)).reshape(-1, 2); n = len(pts)
        for x, y in pts: cv2.circle(img, (int(x), int(y)), 6, (255, 255, 0), 2)
    return info, n


def frame_loop(args):
    K, D, size, _ = load_intrinsics("global"); loc = json.loads(LOC.read_text())
    rv = np.array(loc["rvec"], np.float64).reshape(3, 1); tv = np.array(loc["tvec_mm"], np.float64).reshape(3, 1)
    cfg = load_config(); board = Board(cfg, cfg["real_robot"].get("plays", "white")); top = cfg["board"]["top_z_m"] * 1000
    names = [f + str(r) for f in "abcdefgh" for r in range(1, 9)]; cent = {n: board.square_center(n)[:2] * 1000 for n in names}
    xs = [-120 + 30 * i for i in range(9)]; ys = [90 + 30 * i for i in range(9)]
    lock_camera(args.device, args.exposure)
    for c in ["focus_automatic_continuous=0"]: subprocess.run(["v4l2-ctl", "-d", args.wrist, f"--set-ctrl={c}"], capture_output=True)
    time.sleep(0.8)
    fixed = Cam(args.device, size[0], size[1]); wrist = Cam(args.wrist, 1280, 720); fixed.start(); wrist.start(); trail = []
    while True:
        if fixed.frame is None: time.sleep(0.05); continue
        img = fixed.frame.copy()
        if args.plain:                                  # sin superposiciones: imagen en vivo de las dos camaras
            left = cv2.resize(img, (960, 540)); cv2.putText(left, 'FIJA (sin superposicion)', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            right = cv2.resize(wrist.frame, (960, 540)) if wrist.frame is not None else np.zeros((540, 960, 3), np.uint8)
            cv2.putText(right, 'MUNECA', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            ok, jpg = cv2.imencode('.jpg', np.hstack([left, right]), [cv2.IMWRITE_JPEG_QUALITY, 80])
            with lock: latest['jpg'] = jpg.tobytes()
            time.sleep(0.03); continue
        if args.guia:                                   # modo recolocar camara: dibuja donde DEBERIAN caer tablero y marcadores (pose buena guardada)
            def poly(P, col, th=3):
                q = proj(P, rv, tv, K, D).astype(np.int32); cv2.polylines(img, [q.reshape(-1, 1, 2)], True, col, th)
            poly([[-120, 90, top], [120, 90, top], [120, 330, top], [-120, 330, top]], (0, 255, 255), 4)           # tablero (amarillo)
            for mx in (-147.5, 147.5):
                for my in (62.5, 357.5): poly([[mx - 16.65, my - 16.65, 0.5], [mx + 16.65, my - 16.65, 0.5], [mx + 16.65, my + 16.65, 0.5], [mx - 16.65, my + 16.65, 0.5]], (0, 255, 0), 3)
            cv2.rectangle(img, (10, 10), (1500, 64), (0, 0, 0), -1)
            cv2.putText(img, "GUIA: mueve la camara FIJA hasta que el TABLERO real coincida con el rectangulo amarillo y los 4 marcadores con los cuadros verdes", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            left = cv2.resize(img, (960, 540)); right = cv2.resize(wrist.frame, (960, 540)) if wrist.frame is not None else np.zeros((540, 960, 3), np.uint8)
            ok, jpg = cv2.imencode(".jpg", np.hstack([left, right]), [cv2.IMWRITE_JPEG_QUALITY, 75])
            with lock: latest["jpg"] = jpg.tobytes()
            time.sleep(0.03); continue
        for x in xs:
            p = proj([[x, ys[0], top], [x, ys[-1], top]], rv, tv, K, D); cv2.line(img, tuple(p[0].astype(int)), tuple(p[1].astype(int)), (255, 140, 0), 1)
        for y in ys:
            p = proj([[xs[0], y, top], [xs[-1], y, top]], rv, tv, K, D); cv2.line(img, tuple(p[0].astype(int)), tuple(p[1].astype(int)), (255, 140, 0), 1)
        for n in names:
            p = proj([[cent[n][0], cent[n][1], top]], rv, tv, K, D)[0]; cv2.putText(img, n, (int(p[0]) - 14, int(p[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 120), 1, cv2.LINE_AA)
        st = read_status(); lines = ["sin estado del robot"]
        if st and st["age"] < 900 and st.get("tcp_mm") and st.get("target_mm"):
            T, G = np.array(st["tcp_mm"]), np.array(st["target_mm"]); now = time.time(); trail.append((now, T)); trail = [(t, p) for t, p in trail if now - t < 4]
            pg, pgb = proj([G, [G[0], G[1], top]], rv, tv, K, D); pt, ptb = proj([T, [T[0], T[1], top]], rv, tv, K, D)
            cv2.line(img, tuple(pg.astype(int)), tuple(pgb.astype(int)), (0, 255, 0), 1); cv2.circle(img, tuple(pg.astype(int)), 16, (0, 255, 0), 2); cv2.circle(img, tuple(pgb.astype(int)), 7, (0, 255, 0), 2)
            if len(trail) > 1: cv2.polylines(img, [proj([p for _, p in trail], rv, tv, K, D).astype(np.int32)], False, (0, 0, 255), 1)
            cv2.line(img, tuple(pt.astype(int)), tuple(ptb.astype(int)), (0, 0, 255), 1)
            for c, r in ((pt, 14), (ptb, 7)):
                cv2.line(img, (int(c[0] - r), int(c[1])), (int(c[0] + r), int(c[1])), (0, 0, 255), 2); cv2.line(img, (int(c[0]), int(c[1] - r)), (int(c[0]), int(c[1] + r)), (0, 0, 255), 2)
            e = T - G
            lines = [f"{st['label']}  [{st['phase']}]" + (f"  (ultimo estado, hace {st['age']:.0f} s)" if st["age"] > 3 else ""), f"objetivo x={G[0]:+7.1f} y={G[1]:+7.1f} z={G[2]:6.1f}",
                     f"TCP enc.  x={T[0]:+7.1f} y={T[1]:+7.1f} z={T[2]:6.1f}", f"error    dx={e[0]:+5.1f} dy={e[1]:+5.1f} dz={e[2]:+5.1f} |e|={np.linalg.norm(e):.1f} mm"]
        cv2.rectangle(img, (10, 10), (900, 20 + 40 * len(lines)), (0, 0, 0), -1)
        for k, t in enumerate(lines): cv2.putText(img, t, (20, 46 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        left = cv2.resize(img, (960, 540)); cv2.putText(left, "FIJA | azul rejilla | verde objetivo | rojo TCP enc.", (10, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if wrist.frame is not None:
            w = wrist.frame.copy(); okr, jr = cv2.imencode('.jpg', w, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with lock: latest['wrist_raw'] = jr.tobytes() if okr else None
            info, ncor = wrist_overlay(w); right = cv2.resize(w, (960, 540))
            cv2.rectangle(right, (0, 0), (960, 64), (0, 0, 0), -1); cv2.putText(right, info, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(right, f"esquinas de damero: {ncor}", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(right, "MUNECA | rojo pads | amarillo punto medio | cian esquinas", (10, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            right = np.zeros((540, 960, 3), np.uint8); cv2.putText(right, "camara de muneca sin imagen", (30, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        ok, jpg = cv2.imencode(".jpg", np.hstack([left, right]), [cv2.IMWRITE_JPEG_QUALITY, 75])
        with lock: latest["jpg"] = jpg.tobytes()
        time.sleep(0.03)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/wrist_raw.jpg"):
            with lock: j = latest["wrist_raw"]
            if j is None: self.send_response(503); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(j)
        elif self.path.startswith("/frame.jpg"):
            with lock: j = latest["jpg"]
            if j is None: self.send_response(503); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(j)
        elif self.path.startswith("/stream"):
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
            try:
                while True:
                    with lock: j = latest["jpg"]
                    if j: self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                    time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError): pass
        else:
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
            self.wfile.write(b"<html><body style='margin:0;background:#111'><img src='/stream' style='width:100%'></body></html>")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._REDRAGON_Live_Camera_SN0001-video-index0"); ap.add_argument("--wrist", default="/dev/v4l/by-id/usb-Arducam_Arducam_5MP_USB_Camera_YL20240927V0-video-index0")
    ap.add_argument("--port", type=int, default=8765); ap.add_argument("--plain", action="store_true", help="solo las dos camaras en vivo, sin ninguna superposicion"); ap.add_argument("--guia", action="store_true", help="solo imagen en vivo + contorno guia del tablero y marcadores (para recolocar la camara fija)"); ap.add_argument("--exposure", type=int, default=600)
    a = ap.parse_args(); sys.stdout.reconfigure(line_buffering=True)
    threading.Thread(target=frame_loop, args=(a,), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H); print(f"Visor listo: abre http://127.0.0.1:{a.port}  (Ctrl+C para cerrar)")
    try: srv.serve_forever()
    except KeyboardInterrupt: pass


if __name__ == "__main__":
    main()
