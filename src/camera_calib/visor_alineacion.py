#!/usr/bin/env python3
"""Visor local de encuadre para la Redragon. Solo lee imágenes."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import cv2
import numpy as np

from servo_hibrido import foto, localizar_tablero, load_config
from verificar_fija import centers


PAGINA = b"""<!doctype html><html lang=es><meta charset=utf-8>
<meta name=viewport content='width=device-width, initial-scale=1'>
<title>Alineaci&oacute;n de Redragon</title>
<style>
:root{color-scheme:dark;font:16px system-ui;background:#101317;color:#eef2f6}body{margin:0}
main{width:min(96vw,calc((100dvh - 155px)*16/9));margin:14px auto}header,footer{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:20px;margin:0}button{font:inherit;color:inherit;background:#212932;border:1px solid #475561;border-radius:6px;padding:6px 10px;cursor:pointer}
figure{position:relative;aspect-ratio:16/9;margin:10px 0;background:#080a0c}img{width:100%;height:100%;display:block}
figure:fullscreen{width:100%;height:100%;display:grid;place-items:center}figure:fullscreen img{height:100%;object-fit:contain}
output{font-variant-numeric:tabular-nums}small{color:#afbfcb}#estado{color:#eacc7c}
</style>
<main><header><h1>Redragon &middot; Alineaci&oacute;n</h1><button id=expandir>Pantalla completa</button></header>
<figure id=visor><img id=imagen alt='Redragon en vivo con gu&iacute;as de encuadre'></figure>
<footer><output id=estado>Conectando con la c&aacute;mara&hellip;</output><small>Blanco: centro de imagen &middot; cian: margen &middot; magenta: lado a</small></footer></main>
<script>
const vista=document.querySelector('#visor'), img=document.querySelector('#imagen'), estado=document.querySelector('#estado');
async function actualizar(){
  try{
    const datos=await (await fetch('/estado',{cache:'no-store'})).json();
    estado.textContent=datos.mensaje;
    if(datos.angulo!==null)estado.textContent+=` | ${datos.altura.toFixed(0)} cm | ${datos.angulo.toFixed(0)}\u00b0 respecto a la mesa`;
    img.src='/imagen?'+Date.now();
  }catch{estado.textContent='Visor desconectado';}
  setTimeout(actualizar,200);
}
document.querySelector('#expandir').onclick=()=>vista.requestFullscreen();
actualizar();
</script></html>"""


class Visor:
    def __init__(self):
        self.cfg = load_config()
        self.fotograma = None
        self.geometria = None
        self.error = None
        self.detenido = threading.Event()

    def adquirir(self):
        previo = b""
        while not self.detenido.is_set():
            try:
                imagen, jpeg = foto("fixed")
                if jpeg != previo:
                    self.fotograma = (time.monotonic(), imagen)
                    previo = jpeg
                self.error = None
            except (OSError, RuntimeError) as exc:
                self.error = str(exc)
            self.detenido.wait(.12)

    def medir(self):
        ultimo = None
        while not self.detenido.is_set():
            muestra = self.fotograma
            if muestra is not None and muestra is not ultimo:
                ultimo = muestra
                ts, imagen = muestra
                try:
                    _, resumen, L = localizar_tablero(imagen, self.cfg)
                except (RuntimeError, OSError, ValueError, cv2.error):
                    self.geometria = None
                else:
                    self.geometria = (ts, resumen, L, reducir(imagen))
            self.detenido.wait(.30)

    def datos(self):
        muestra, geometria = self.fotograma, self.geometria
        if muestra is None or self.error or time.monotonic() - muestra[0] > 1.5:
            return None, None, "Sin fotograma reciente de la Redragon"
        ts, imagen = muestra
        if geometria is None or abs(ts - geometria[0]) > 1.4:
            return imagen, None, "Muestra el tablero vacío y deja visible todo el borde"
        diferencia = cv2.absdiff(reducir(imagen), geometria[3])
        if np.mean(diferencia > 25) > .035:
            return imagen, None, "Ajustando el encuadre"
        return imagen, geometria[1:3], "49 esquinas detectadas"


def reducir(imagen):
    gris = cv2.cvtColor(cv2.resize(imagen, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gris, (5, 5), 0)


def dibujar(imagen, geometria):
    if imagen is None:
        imagen = np.zeros((540, 960, 3), np.uint8)
    h, w = imagen.shape[:2]
    ancho = 1180
    escala = min(1.0, ancho / w)
    lienzo = cv2.resize(imagen, (round(w * escala), round(h * escala)), interpolation=cv2.INTER_AREA)
    alto, ancho = lienzo.shape[:2]
    cian, blanco, magenta = (255, 230, 80), (245, 245, 245), (240, 95, 255)
    centro = (ancho // 2, alto // 2)
    cv2.rectangle(lienzo, (round(.08 * ancho), round(.08 * alto)),
                  (round(.92 * ancho), round(.92 * alto)), cian, 1, cv2.LINE_AA)
    cv2.line(lienzo, (0, centro[1]), (ancho - 1, centro[1]), blanco, 1, cv2.LINE_AA)
    cv2.line(lienzo, (centro[0], 0), (centro[0], alto - 1), blanco, 1, cv2.LINE_AA)
    if geometria is None:
        return lienzo
    _, L = geometria
    _, H = centers(L)
    G = np.stack(np.meshgrid(np.arange(9) - 1, np.arange(9) - 1), axis=-1).astype(np.float32)
    G = cv2.perspectiveTransform(G.reshape(1, -1, 2), H).reshape(9, 9, 2)
    pts = np.rint(G * escala).astype(np.int32)
    for i in range(9):
        cv2.line(lienzo, tuple(pts[i, 0]), tuple(pts[i, 8]), cian, 1, cv2.LINE_AA)
        cv2.line(lienzo, tuple(pts[0, i]), tuple(pts[8, i]), cian, 1, cv2.LINE_AA)
    cv2.line(lienzo, tuple(pts[0, 0]), tuple(pts[8, 0]), magenta, 3, cv2.LINE_AA)
    cv2.drawMarker(lienzo, tuple(pts[4, 4]), magenta, cv2.MARKER_CROSS, 32, 3, cv2.LINE_AA)
    for fila, col, texto in ((0, 0, "a8"), (8, 0, "a1"), (0, 8, "h8"), (8, 8, "h1")):
        u, v = pts[fila, col]
        p = (int(np.clip(u + 6, 4, ancho - 27)), int(np.clip(v - 6, 22, alto - 6)))
        cv2.putText(lienzo, texto, p, cv2.FONT_HERSHEY_SIMPLEX, .6, (10, 10, 10), 4, cv2.LINE_AA)
        cv2.putText(lienzo, texto, p, cv2.FONT_HERSHEY_SIMPLEX, .6, magenta if col == 0 else blanco, 1, cv2.LINE_AA)
    return lienzo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--puerto", type=int, default=8768)
    args = ap.parse_args()
    visor = Visor()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            ruta = self.path.partition("?")[0]
            if ruta == "/":
                payload, tipo = PAGINA, "text/html; charset=utf-8"
            elif ruta in ("/imagen", "/estado"):
                imagen, geometria, mensaje = visor.datos()
                if ruta == "/imagen":
                    payload = cv2.imencode(".jpg", dibujar(imagen, geometria))[1].tobytes()
                    tipo = "image/jpeg"
                else:
                    datos = geometria[0] if geometria else None
                    payload = json.dumps({"mensaje": mensaje, "angulo": datos["angulo_mesa_deg"] if datos else None,
                                          "altura": datos["camara_desde_centro_mm"][2] / 10 if datos else None}).encode()
                    tipo = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", tipo)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", args.puerto), Handler) as servidor:
        for tarea in (visor.adquirir, visor.medir):
            threading.Thread(target=tarea, daemon=True).start()
        print(f"Visor Redragon en http://127.0.0.1:{args.puerto}/", flush=True)
        try:
            servidor.serve_forever()
        finally:
            visor.detenido.set()


if __name__ == "__main__":
    main()
