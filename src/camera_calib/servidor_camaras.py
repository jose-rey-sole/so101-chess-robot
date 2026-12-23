#!/usr/bin/env python3
"""SERVIDOR DE CAMARAS: es el UNICO proceso que abre las dos camaras; los demas scripts (servo visual, capturas) piden los fotogramas por HTTP, y tu ves los dos en el navegador.
  cd src && ./py.sh camera_calib/servidor_camaras.py          # Ctrl+C para cerrar
  Navegador: http://127.0.0.1:8766  (izquierda: camara fija, derecha: camara de muneca, con la linea del punto medio de los pads)
  Para los scripts: /fixed_raw.jpg (1920x1080) y /wrist_raw.jpg (1280x720), JPEG calidad 95; si el servidor no esta, los scripts abren las camaras ellos mismos (como antes)."""
import sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
import cameras, board_pose as BP
LATEST = {"fixed": None, "wrist": None}; LOCK = threading.Lock()

def reader(name, dev, w, h):
    """lee la camara sin parar; si deja de entregar fotogramas NUEVOS (nada o el mismo repetido > 2 s: la camara se queda congelada) cierra y vuelve a abrirla"""
    def open_():
        c = cv2.VideoCapture(dev, cv2.CAP_V4L2); c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); c.set(cv2.CAP_PROP_FRAME_WIDTH, w); c.set(cv2.CAP_PROP_FRAME_HEIGHT, h); return c
    c = open_(); last_change = time.time(); prev = None; reopen = 0
    def lock(c):
        """FIJA balance de blancos y exposicion en los valores que la camara ya resolvio (camara fija): sin esto, el tono (cian/naranja) y el brillo derivan y los umbrales de color de la deteccion de piezas dejan de valer"""
        try:
            for _ in range(40): c.read()
            wb = c.get(cv2.CAP_PROP_WB_TEMPERATURE); ex = c.get(cv2.CAP_PROP_EXPOSURE)
            try: ex = int((ROOT / "reports/exposicion_fija.txt").read_text())          # tras una reconexion el registro vuelve al valor de fabrica: usar la exposicion ajustada
            except Exception: pass
            if wb < 2800: wb = 4600
            c.set(cv2.CAP_PROP_AUTO_WB, 0); c.set(cv2.CAP_PROP_WB_TEMPERATURE, wb); c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)      # alternar auto -> manual: tras reconectar el USB solo asi se aplica la exposicion (27-nov)
            for _ in range(30): c.read()
            c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1); c.set(cv2.CAP_PROP_EXPOSURE, ex // 2 if ex > 1 else 300)
            for _ in range(15): c.read()
            c.set(cv2.CAP_PROP_EXPOSURE, ex - 1)                         # el driver solo aplica la exposicion al sensor si el valor CAMBIA: sin esto el registro dice 600 y la imagen sale oscura (27-nov)
            for _ in range(5): c.read()
            c.set(cv2.CAP_PROP_EXPOSURE, ex)
            print(f"[{name}] balance de blancos y exposicion FIJADOS: WB={wb:.0f} K, exposicion={ex:.0f} (auto_wb={c.get(cv2.CAP_PROP_AUTO_WB):.0f}, auto_exp={c.get(cv2.CAP_PROP_AUTO_EXPOSURE):.0f})", flush=True)
        except Exception as e: print(f"[{name}] no se pudo fijar WB/exposicion: {e}", flush=True)
    if name == "fixed": lock(c)
    while True:
        ok, f = c.read()
        if ok:
            sig = f[::97, ::101].tobytes()                                  # firma barata del fotograma; el ruido del sensor la cambia siempre
            if sig != prev: prev = sig; last_change = time.time(); LATEST[name + "_t"] = last_change
            with LOCK: LATEST[name] = f
        else: time.sleep(0.05)
        if time.time() - last_change > 2.0:
            reopen += 1; print(f"[{name}] sin fotogramas nuevos desde hace 2 s: reabro la camara (#{reopen})", flush=True)
            try: c.release()
            except Exception: pass
            time.sleep(0.5); c = open_(); last_change = time.time(); prev = None
            if name == "fixed": lock(c)

def jpg(img, q=95): ok, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q]); return b.tobytes()

def _panel(name, title):
    """ultima imagen de estimacion guardada por los scripts (reports/phase5_handeye/<name>) con su antiguedad; gris si todavia no existe"""
    p = ROOT / "reports/phase5_handeye" / name; im = cv2.imread(str(p)) if p.exists() else None
    if im is None: im = np.full((540, 960, 3), 40, np.uint8); age = "sin datos"
    else: im = cv2.resize(im, (960, 540)); age = f"hace {int(time.time() - p.stat().st_mtime)} s"
    cv2.putText(im, f"{title} - {age}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2); return im

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, body, ctype="image/jpeg"): self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        with LOCK: f, w = LATEST["fixed"], LATEST["wrist"]
        if self.path.startswith("/wrist_raw.jpg") and time.time() - LATEST.get("wrist_t", 0) > 1.5: w = None      # camara caida: NO servir el ultimo fotograma como si fuera nuevo
        if self.path.startswith("/fixed_raw.jpg") and time.time() - LATEST.get("fixed_t", 0) > 1.5: f = None
        if self.path.startswith("/fixed_raw.jpg") and f is not None: return self._send(jpg(f))
        if self.path.startswith("/wrist_raw.jpg") and w is not None: return self._send(jpg(w))
        if self.path.startswith("/vista.jpg") and f is not None and w is not None:
            a = cv2.resize(f, (960, 540)); b = w.copy(); cv2.line(b, (515, 0), (515, 720), (255, 0, 255), 1); b = cv2.resize(b, (960, 540)); img = np.hstack([a, b]); img = np.vstack([img, np.hstack([_panel("medir_destino_ultima.jpg", "ESTIMACION CASILLA+BASE (fija)"), _panel("vs_band_ultima.jpg", "ESTIMACION BANDA PEON-PADS (muneca)")])])
            cv2.putText(img, "FIJA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3); cv2.putText(img, "MUNECA", (980, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3); return self._send(jpg(img, 80))
        if self.path in ("/", "/index.html"): return self._send(b"<html><body style='margin:0;background:#111'><img id=i style='width:100%'><script>setInterval(()=>{i.src='/vista.jpg?'+Date.now()},200)</script></body></html>", "text/html")
        self.send_response(404); self.end_headers()

if __name__ == "__main__":
    try: ex0 = int((ROOT / "reports/exposicion_fija.txt").read_text())            # exposicion ajustada a la luz actual (calib_radial.exposicion)
    except Exception: ex0 = 600
    BP.lock_camera(cameras.FIXED_DEV, ex0); time.sleep(0.5)
    threading.Thread(target=reader, args=("fixed", cameras.FIXED_DEV, 1920, 1080), daemon=True).start(); threading.Thread(target=reader, args=("wrist", cameras.WRIST_DEV, 1280, 720), daemon=True).start()
    print("servidor de camaras en http://127.0.0.1:8766  (Ctrl+C para cerrar)"); ThreadingHTTPServer(("127.0.0.1", 8766), Handler).serve_forever()
