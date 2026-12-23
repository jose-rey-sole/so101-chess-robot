#!/usr/bin/env python3
"""VISOR EN VIVO de la DETECCION del tablero y del ChArUco en las dos camaras (navegador: http://127.0.0.1:8766). No toca el bus ni mueve nada.
  cd src && ./py.sh camera_calib/ver_deteccion.py        # Ctrl+C para cerrar (libera las camaras)
IZQUIERDA - camara FIJA: esquinas interiores 7x7 del tablero (verde, con la separacion media en mm segun la homografia medida) y esquinas/ids del ChArUco (magenta).
DERECHA   - camara de MUNECA: esquinas/ids del ChArUco (magenta) y puntas rojas de los pads."""
import sys, json, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
import cameras, board_pose as BP, calibrate_intrinsics as ci
from localize_platform import load_intrinsics
Kg, Dg, _, _ = load_intrinsics("global"); Kw, Dw, _, _ = load_intrinsics("wrist")
spec = json.load(open(ROOT / "reports/phase5_handeye/charuco_tablero.json")); ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = spec["square_m"], spec["marker_m"], spec.get("cols", 6), spec.get("rows", 8)
board = ci.make_board(); det = cv2.aruco.CharucoDetector(board)
try: H = np.load(ROOT / "reports/phase5_handeye/H_tablero.npy")
except Exception: H = None
FRAME = {"png": b""}; LOCK = threading.Lock()

def cap(dev, w, h):
    c = cv2.VideoCapture(dev, cv2.CAP_V4L2); c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); c.set(cv2.CAP_PROP_FRAME_WIDTH, w); c.set(cv2.CAP_PROP_FRAME_HEIGHT, h); return c

def draw_charuco(img, gray):
    cc, cid, mc, mid = det.detectBoard(gray); n = 0 if cc is None else len(cc)
    if mc is not None and len(mc): cv2.aruco.drawDetectedMarkers(img, mc, mid, (255, 0, 255))
    if cc is not None:
        for p in cc.reshape(-1, 2): cv2.circle(img, (int(p[0]), int(p[1])), 7, (255, 0, 255), 2)
    return n

def loop():
    BP.lock_camera(cameras.FIXED_DEV, 600); cf = cap(cameras.FIXED_DEV, 1920, 1080); cw = cap(cameras.WRIST_DEV, 1280, 720); t0 = 0
    while True:
        okf, f = cf.read(); okw, w = cw.read()
        if not okf or not okw: time.sleep(0.05); continue
        if time.time() - t0 < 0.25: continue                       # ~4 fps de deteccion
        t0 = time.time(); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        nf = draw_charuco(f, g); x0, y0, x1, y1 = 520, 120, 1420, 1050; roi = cv2.GaussianBlur(g[y0:y1, x0:x1], (0, 0), 2)
        ok, c7 = cv2.findChessboardCorners(roi, (7, 7), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE); txt = "tablero: NO detectado"
        if ok:
            c7 = (c7 + np.array([x0, y0], np.float32)).astype(np.float32); c7 = cv2.cornerSubPix(g, c7, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)); P = c7.reshape(7, 7, 2)
            for r in range(7):
                for c in range(7):
                    cv2.circle(f, (int(P[r, c, 0]), int(P[r, c, 1])), 6, (0, 255, 0), -1)
                    if c < 6: cv2.line(f, (int(P[r, c, 0]), int(P[r, c, 1])), (int(P[r, c + 1, 0]), int(P[r, c + 1, 1])), (0, 200, 0), 1)
                    if r < 6: cv2.line(f, (int(P[r, c, 0]), int(P[r, c, 1])), (int(P[r + 1, c, 0]), int(P[r + 1, c, 1])), (0, 200, 0), 1)
            # extrapolacion a la rejilla COMPLETA 9x9 (esquinas exteriores del area jugable) con una homografia ideal->imagen ajustada a las 49 interiores
            gx, gy = np.meshgrid(np.arange(7), np.arange(7)); Hi, _ = cv2.findHomography(np.c_[gx.ravel(), gy.ravel()].astype(np.float32), c7.reshape(-1, 2), 0)
            gx9, gy9 = np.meshgrid(np.arange(-1, 8), np.arange(-1, 8)); G9 = np.c_[gx9.ravel(), gy9.ravel()].astype(np.float32).reshape(-1, 1, 2); P9 = cv2.perspectiveTransform(G9, Hi).reshape(9, 9, 2)
            for r in range(9):
                for c in range(9):
                    if r in (0, 8) or c in (0, 8): cv2.circle(f, (int(P9[r, c, 0]), int(P9[r, c, 1])), 9, (255, 255, 0), 2)
            cv2.polylines(f, [np.array([P9[0, 0], P9[0, 8], P9[8, 8], P9[8, 0]]).astype(np.int32)], True, (255, 255, 0), 2)
            txt = "tablero: 49 esquinas interiores (verde) + borde extrapolado (cian)"
            if H is not None:
                u = cv2.undistortPoints(c7.reshape(-1, 1, 2), Kg, Dg, P=Kg); Q = cv2.perspectiveTransform(u, H).reshape(7, 7, 2); st = 0.5 * (np.linalg.norm(np.diff(Q, axis=1), axis=2).mean() + np.linalg.norm(np.diff(Q, axis=0), axis=2).mean()); txt += f" | casilla {st:.2f} mm"
        cv2.putText(f, f"{txt} | ChArUco: {nf} esquinas", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        gw = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY); nw = draw_charuco(w, gw)
        cv2.putText(w, f"ChArUco: {nw} esquinas", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        a = cv2.resize(f, (960, 540)); b = cv2.resize(w, (960, 540)); img = np.hstack([a, b]); ok2, png = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with LOCK: FRAME["png"] = png.tobytes()

class H_(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/frame.jpg"):
            with LOCK: b = FRAME["png"]
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b); return
        html = b"<html><body style='margin:0;background:#111'><img id=i style='width:100%'><script>setInterval(()=>{i.src='/frame.jpg?'+Date.now()},250)</script></body></html>"
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(html)

if __name__ == "__main__":
    threading.Thread(target=loop, daemon=True).start(); print("visor en http://127.0.0.1:8766  (Ctrl+C para cerrar)"); ThreadingHTTPServer(("127.0.0.1", 8766), H_).serve_forever()
