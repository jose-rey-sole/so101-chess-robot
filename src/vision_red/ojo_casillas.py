#!/usr/bin/env python3
"""Proceso auxiliar (venv con torch): recibe por stdin {"npy": ruta} con la foto completa de la camara fija y responde
{"p": 64x3} (vacia, blanca, negra) en el orden casillas.NOMBRES."""
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI)); sys.dont_write_bytecode = True
import torch                                                        # noqa: E402
import casillas as C                                                # noqa: E402
import alinear as A                                                  # noqa: E402

vista = dict(quads=A.QUADS, t=0.0)
red = C.Red().cuda().eval()
red.load_state_dict(torch.load(AQUI / "red_casillas.pt", weights_only=True))


def seguir_camara(img):
    """cada 1,5 s vuelve a situar las casillas; si no puede asegurarlo conserva las ultimas buenas."""
    if time.time() - vista["t"] < 1.5:
        return
    H = A.homografia(img)
    if H is not None:
        vista.update(quads=A.cuadros(H), t=time.time())


def leer(img):
    seguir_camara(img)
    with torch.no_grad():
        return C.probar(red, [dict(x=C.recortes(img, vista["quads"]), y=np.zeros(64, int))])[0]


leer(np.zeros((1080, 1920, 3), np.uint8))                           # calentar la GPU
vista["t"] = 0.0
print("listo", flush=True)
for linea in sys.stdin:
    try:
        print(json.dumps(dict(p=leer(np.load(json.loads(linea)["npy"])).tolist())), flush=True)
    except Exception as e:
        print(json.dumps(dict(fallo=repr(e))), flush=True)
