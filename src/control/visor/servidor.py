#!/usr/bin/env python3
"""Servidor del visor de partida.   python3 servidor.py --simulado [--escala 0.3] [--puerto 8770] [--abrir]
Abrir http://127.0.0.1:8770 en el monitor (pantalla completa, F11)."""
import argparse, json, mimetypes, os, sys, urllib.request, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

def host_local(host):
    return host.split(":", 1)[0] in ("127.0.0.1", "localhost")

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from juego import Juego, Motor
from sim import SimBackend

J = None
G = None          # gemelo digital MuJoCo (si no se puede dibujar, el frontend usa el esquema)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/estado":
            return self._json(dict(J.snapshot(), gemelo=bool(G and G.jpg),
                                   modelo_mujoco=G.nombre_modelo if G and G.jpg else None))
        if p == "/cam/gemelo":
            jpg = G.jpg if G else None
            if not jpg: self.send_response(503); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(jpg))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(jpg); return
        if p in ("/cam/fija", "/cam/muneca"):                      # proxy del servidor de camaras existente (solo lectura)
            try: b = urllib.request.urlopen("http://127.0.0.1:8766/" + ("fixed_raw.jpg" if p == "/cam/fija" else "wrist_raw.jpg"), timeout=3).read()
            except Exception: self.send_response(503); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b); return
        if p == "/api/pgn":
            b = J.snapshot()["pgn"].encode()
            self.send_response(200); self.send_header("Content-Type", "application/x-chess-pgn")
            self.send_header("Content-Disposition", "attachment; filename=partida.pgn"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        p = "/index.html" if p == "/" else p
        web = Path(AQUI) / "web"
        f = (web / p.lstrip("/")).resolve()
        if not f.is_relative_to(web) or not f.is_file():
            self.send_response(404); self.end_headers(); return
        b = open(f, "rb").read()
        self.send_response(200); self.send_header("Content-Type", mimetypes.guess_type(f)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        # La API de control es local. Una página de otro origen no puede enviar órdenes al brazo.
        if not host_local(self.headers.get("Host", "")) or self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
            return self._json(dict(ok=False), 403)
        if self.path != "/api/accion": self.send_response(404); self.end_headers(); return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 4096:
                return self._json(dict(ok=False), 400)
            d = json.loads(self.rfile.read(n))
            if not isinstance(d, dict):
                return self._json(dict(ok=False), 400)
            a = d.get("accion")
            if getattr(J, "enviar_orden", None):
                return self._json(J.enviar_orden(a, d))
            ok = False
            if a == "nueva":
                ok = J.nueva(d.get("nombre"), d.get("nivel", 10), d.get("modo", "stockfish"), d.get("nombre2"))
            elif a == "listo":
                ok = J.listo()
            elif a == "preview":
                ok = J.preview(d.get("desde", ""), d.get("hasta", ""), uci=d.get("uci"))
            elif a == "jugada":
                ok = J.jugada(d.get("uci"))
            elif a == "rendirse":
                ok = J.rendirse(d.get("bando", "w"))
            elif a == "cambiada":
                ok = J.cambiada()
            return self._json(dict(ok=ok))
        except (TypeError, ValueError, OSError):
            return self._json(dict(ok=False, error="La orden no se pudo procesar."), 400)


def main():
    global J
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulado", action="store_true"); ap.add_argument("--real", action="store_true", help="EN VIVO: muestra la partida de control/jugar.py"); ap.add_argument("--escala", type=float, default=1.0, help="factor de tiempo de la simulación (0.3 = más rápido)")
    ap.add_argument("--puerto", type=int, default=8770); ap.add_argument("--stockfish", default=None); ap.add_argument("--abrir", action="store_true")
    ap.add_argument("--referencia-tablero", type=Path, help="fondo y retícula del tablero imantado usados en la partida real")
    ap.add_argument("--estado", type=Path, help="archivo de estado que escribe la partida real")
    a = ap.parse_args()
    if a.simulado == a.real: sys.exit("elige UNO: --real o --simulado")
    if a.real:
        from real import Espejo
        J = Espejo(a.referencia_tablero, a.estado)
    else: J = Juego(SimBackend(a.escala), Motor(a.stockfish))
    global G
    try:
        from gemelo import Gemelo
        G = Gemelo(J.snapshot)
    except Exception as e: print("gemelo MuJoCo no disponible:", e)
    srv = ThreadingHTTPServer(("127.0.0.1", a.puerto), H)
    url = f"http://127.0.0.1:{a.puerto}"
    modo_txt = "EN VIVO" if a.real else "motor: %s, simulado, escala %s" % (J.motor.nombre, a.escala)
    print(f"Visor en {url}   ({modo_txt})")
    if a.abrir: webbrowser.open(url)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: J.motor.cerrar()


if __name__ == "__main__":
    main()
