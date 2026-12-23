#!/usr/bin/env python3
"""Visor en vivo de la cámara fija con detecciones, en ventana local o navegador.
  python -I vision_yolo/visor_yolo.py [--pesos runs/base/weights/best.pt] [--puerto 8780] [--conf 0.25]
Abre http://127.0.0.1:8780  . Casilla 'modelo' = activar/desactivar detecciones; deslizador = umbral de confianza. Solo LEE la camara (servidor_camaras en 8766); no la toca."""
import argparse, json, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np, cv2

ROOT = Path(__file__).resolve().parent
ESTADO = dict(modelo=True, conf=0.25, ms=0.0, fps=0.0, n=0, camara=False, clases={}, frame=None,
              error=None)
LOCK = threading.Lock()
VENTANA = "Cherry Bot | YOLO"


def dibujar(img, resultado):
    clases = {}
    for x0, y0, x1, y1, confianza, clase in resultado.boxes.data.cpu().tolist():
        x0, y0, x1, y1 = (round(v) for v in (x0, y0, x1, y1))
        nombre = resultado.names[int(clase)]
        color = (239, 207, 81) if nombre.startswith("w") else (96, 172, 250)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        texto = f"{nombre}  {confianza:.0%}"
        ancho, alto = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0]
        izquierda = min(x0, img.shape[1] - ancho - 12)
        inferior = max(y0, alto + 12)
        cv2.rectangle(img, (izquierda, inferior - alto - 12), (izquierda + ancho + 12, inferior), color, -1)
        cv2.putText(img, texto, (izquierda + 6, inferior - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (18, 21, 26), 2, cv2.LINE_AA)
        clases[nombre] = clases.get(nombre, 0) + 1
    return clases


def bucle(args, detener):
    from ultralytics import YOLO

    m = YOLO(str(args.pesos))
    t_prev = None
    while not detener.is_set():
        inicio = time.monotonic()
        try:
            with urllib.request.urlopen(args.camara, timeout=2) as respuesta:
                img = cv2.imdecode(np.frombuffer(respuesta.read(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("JPEG inválido")
        except (OSError, ValueError, cv2.error):
            img = np.full((720, 1280, 3), (21, 24, 31), np.uint8)
            cv2.putText(img, "Esperando imagen de la Redragon", (65, 365), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (210, 218, 230), 2, cv2.LINE_AA)
            frame = img if args.local else cv2.imencode(".jpg", img)[1].tobytes()
            with LOCK:
                ESTADO.update(frame=frame, camara=False, fps=0.0, ms=0.0, n=0, clases={})
            t_prev = None
            detener.wait(0.35)
            continue
        with LOCK:
            activo, confianza = ESTADO["modelo"], ESTADO["conf"]
        clases = {}
        if activo:
            resultado = m.predict(img, imgsz=args.imgsz, conf=confianza, verbose=False)[0]
            clases = dibujar(img, resultado)
        imagen = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
        frame = imagen if args.local else cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        ahora = time.monotonic()
        fps = 1 / max(ahora - t_prev, 1e-3) if t_prev is not None else 0.0
        with LOCK:
            ESTADO.update(frame=frame, camara=True, n=sum(clases.values()), clases=clases,
                          fps=fps, ms=(ahora - inicio) * 1000)
        t_prev = ahora
        if args.fps:
            detener.wait(max(0, 1 / args.fps - (ahora - inicio)))


def ejecutar_modelo(args, detener):
    try:
        bucle(args, detener)
    except Exception as exc:
        with LOCK:
            ESTADO["error"] = str(exc)
        print(f"Error de YOLO: {exc}", flush=True)


def ventana_local(detener):
    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(VENTANA, 1100, 660)
    ultimo = None
    estado_previo = None
    fondo = np.full((720, 1280, 3), (21, 24, 31), np.uint8)
    try:
        while not detener.is_set():
            with LOCK:
                frame = ESTADO["frame"]
                camara, activo = ESTADO["camara"], ESTADO["modelo"]
                n, fps, ms, error = (ESTADO[k] for k in ("n", "fps", "ms", "error"))
            estado = (error, activo)
            if frame is not ultimo or estado != estado_previo:
                if error:
                    detalle = "Error de YOLO. Revisa la terminal."
                elif frame is None:
                    detalle = "Cargando modelo..."
                elif camara and activo:
                    detalle = f"{n} detecciones    |    {fps:.1f} FPS    |    {ms:.0f} ms por imagen"
                elif camara:
                    detalle = "Detecciones en pausa"
                else:
                    detalle = "Sin imagen"
                barra = np.full((48, 1280, 3), (19, 22, 28), np.uint8)
                cv2.putText(barra, "Redragon", (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                            (243, 247, 252), 2, cv2.LINE_AA)
                cv2.putText(barra, detalle, (172, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (192, 200, 213), 1, cv2.LINE_AA)
                cv2.putText(barra, "Espacio  Pausa YOLO     Esc  Cerrar", (910, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.52, (159, 173, 194), 1, cv2.LINE_AA)
                cv2.imshow(VENTANA, np.vstack((barra, frame if frame is not None else fondo)))
                ultimo, estado_previo = frame, estado
            tecla = cv2.waitKey(15) & 0xFF
            if tecla in (27, ord("q")) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == ord(" "):
                with LOCK:
                    ESTADO["modelo"] = not ESTADO["modelo"]
    finally:
        detener.set()
        cv2.destroyAllWindows()


PAGINA = """<!doctype html><meta charset=utf-8><title>Visor YOLO</title><body style="margin:0;background:#111;color:#ddd;font:15px system-ui">
<div style="padding:8px 12px;display:flex;gap:18px;align-items:center;flex-wrap:wrap;background:#1c1c1c">
<label><input type=checkbox id=mod checked> modelo</label>
<label>confianza <input type=range id=conf min=5 max=90 value=25 style="vertical-align:middle"> <b id=cv>0.25</b></label>
<span id=st>...</span></div>
<img src="/stream" style="width:100%;display:block">
<script>
const q=(k,v)=>fetch('/set?'+k+'='+v);
mod.onchange=()=>q('modelo',mod.checked?1:0);
conf.oninput=()=>{cv.textContent=(conf.value/100).toFixed(2)};conf.onchange=()=>q('conf',conf.value/100);
setInterval(async()=>{try{const s=await (await fetch('/stats')).json();
st.textContent=s.error?'Error de YOLO. Revisa la terminal.':(s.camara?'Cámara lista':'Sin cámara')+' | '+s.fps.toFixed(1)+' fps | '+s.ms.toFixed(0)+' ms por imagen | '+s.n+' detecciones '+Object.entries(s.clases).map(([k,v])=>k+'×'+v).join(' ')}catch(e){st.textContent='Sin conexión con el visor'}},700);
</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, body, ctype="text/html; charset=utf-8"):
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/": return self._send(PAGINA.encode())
        if u.path == "/stats":
            with LOCK: return self._send(json.dumps({k: v for k, v in ESTADO.items() if k != "frame"}).encode(), "application/json")
        if u.path == "/set":
            try:
                parametros = parse_qs(u.query)
                confianza = float(parametros["conf"][0]) if "conf" in parametros else None
                if confianza is not None and not 0.01 <= confianza <= 0.99:
                    raise ValueError
            except ValueError:
                self.send_error(400)
                return
            with LOCK:
                if "modelo" in parametros:
                    ESTADO["modelo"] = parametros["modelo"][0] == "1"
                if confianza is not None:
                    ESTADO["conf"] = confianza
            return self._send(b"ok", "text/plain")
        if u.path == "/frame.jpg":
            with LOCK: f = ESTADO["frame"]
            return self._send(f, "image/jpeg") if f else self._send(b"", "text/plain")
        if u.path == "/stream":
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers(); ultimo = None
            try:
                while True:
                    with LOCK: f = ESTADO["frame"]
                    if f is not None and f is not ultimo:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(f) + f + b"\r\n"); ultimo = f
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError): return
        self.send_response(404); self.end_headers()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--pesos", type=Path, default=ROOT / "runs/base/weights/best.pt"); ap.add_argument("--puerto", type=int, default=8780)
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--imgsz", type=int, default=1280); ap.add_argument("--camara", default="http://127.0.0.1:8766/fixed_raw.jpg")
    ap.add_argument("--local", action="store_true", help="abre una ventana de escritorio sin servidor web adicional")
    ap.add_argument("--fps", type=float, help="límite de imágenes por segundo (10 en la ventana local)")
    a = ap.parse_args()
    if not 0.01 <= a.conf <= 0.99:
        ap.error("--conf debe estar entre 0.01 y 0.99")
    if a.fps is not None and (not np.isfinite(a.fps) or a.fps <= 0):
        ap.error("--fps debe ser un número positivo")
    if a.local and a.fps is None:
        a.fps = 10
    ESTADO["conf"] = a.conf
    detener = threading.Event()
    threading.Thread(target=ejecutar_modelo, args=(a, detener), daemon=True).start()
    if a.local:
        print(f"Visor local {VENTANA}  (pesos: {a.pesos})", flush=True)
        ventana_local(detener)
    else:
        print(f"Visor en http://127.0.0.1:{a.puerto}  (pesos: {a.pesos})", flush=True)
        ThreadingHTTPServer(("127.0.0.1", a.puerto), H).serve_forever()
