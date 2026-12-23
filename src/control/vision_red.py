"""Lectura del tablero con la red por casilla de la camara fija (src/vision_red). La usa jugar.py con --vision_red.
La red corre en un proceso aparte porque este entorno no tiene torch. Las casillas estan fijadas en
src/calibrado/cuadros_fija.json: si se mueve la camara fija hay que regenerarlas (src/calibrado/cuadros.py)."""
import sys
import os
import atexit
import json
import select
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

TORCH = os.environ.get("SO101_TORCH_PYTHON", sys.executable)   # interprete con torch
OJO = Path(__file__).resolve().parents[1] / "vision_red/ojo_casillas.py"
CUADROS = Path(__file__).resolve().parents[1] / "calibrado/cuadros_fija.json"
NOMBRES = [f + str(r) for r in range(8, 0, -1) for f in "abcdefgh"]
DUDA = 0.6                      # por debajo de esta probabilidad la casilla es "?" y no coincide con nada
_ojo = {}


def _cerrar():
    p, d = _ojo.pop("proc", None), _ojo.pop("dir", None)
    if p is not None:
        p.kill()
    if d is not None:
        shutil.rmtree(d, ignore_errors=True)


def _responder(proc, espera):
    if not select.select([proc.stdout], [], [], espera)[0]:
        raise RuntimeError("la red de la camara fija no responde")
    linea = proc.stdout.readline()
    if not linea:
        raise RuntimeError("la red de la camara fija se cerro (¿GPU ocupada?)")
    return linea.strip()


def _arrancar():
    p = _ojo.get("proc")
    if p is not None and p.poll() is None:
        return p
    _cerrar()
    _ojo["dir"] = tempfile.mkdtemp(prefix="ojo_casillas_", dir="/dev/shm")
    p = _ojo["proc"] = subprocess.Popen([TORCH, "-I", "-W", "ignore", str(OJO)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    while _responder(p, 90) != "listo":
        pass
    return p


atexit.register(_cerrar)


def probabilidades(img):
    p = _arrancar()
    ruta = f"{_ojo['dir']}/foto.npy"
    np.save(ruta, img)
    p.stdin.write(json.dumps(dict(npy=ruta)) + "\n"); p.stdin.flush()
    r = json.loads(_responder(p, 20))
    if "fallo" in r:
        raise RuntimeError("la red de la camara fija fallo: " + r["fallo"])
    return np.array(r["p"])


def ocupa(img):
    """casilla -> None (vacia) / "B" / "N" / "?" (duda)."""
    p = probabilidades(img)
    return {n: ((None, "B", "N")[int(q.argmax())] if q.max() >= DUDA else "?") for n, q in zip(NOMBRES, p)}


def zona(forma):
    """mascara del tablero ampliado, para detectar manos (equivale a jugar.zona_tablero)."""
    pts = np.array(list(json.loads(CUADROS.read_text()).values()), float).reshape(-1, 2)
    c = pts.mean(0); m = np.zeros(forma[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull((c + 1.2 * (pts - c)).astype(np.int32)), 1)
    return m > 0
