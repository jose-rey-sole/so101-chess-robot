#!/usr/bin/env python3
"""Proceso auxiliar (venv con torch): recibe por stdin {"npy": ruta} con un recorte 384x384 centrado donde se espera la pieza
y responde {"u", "v" (px del recorte), "conf"}. Con "mapa": ruta guarda tambien el mapa de calor."""
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI)); sys.dont_write_bytecode = True
import torch                                                        # noqa: E402
from red_muneca import Red, predecir                                # noqa: E402

red = Red().cuda().eval()
red.load_state_dict(torch.load(AQUI / "red_muneca.pt", weights_only=True))
predecir(red, torch.zeros(1, 3, 384, 384, device="cuda"), torch.full((1, 2), 192.0, device="cuda"))   # calentar la GPU
print("listo", flush=True)
for linea in sys.stdin:
    try:
        p = json.loads(linea)
        X = torch.from_numpy(np.load(p["npy"])).permute(2, 0, 1)[None].float().div(255).cuda()
        pos, mapa, peso = predecir(red, X, torch.full((1, 2), 192.0, device="cuda"))
        if p.get("mapa"):
            np.save(p["mapa"], mapa[0].cpu().numpy())
        print(json.dumps(dict(u=float(pos[0, 0]), v=float(pos[0, 1]), conf=float(peso[0]))), flush=True)
    except Exception as e:
        print(json.dumps(dict(fallo=repr(e))), flush=True)
