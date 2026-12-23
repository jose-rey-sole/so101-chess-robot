#!/usr/bin/env python3
"""Lee el tablero con el clasificador por casilla (vacia/blanca/negra). NO toca el robot.
  python -I en_vivo.py foto.jpg [FEN] [foto2.jpg FEN2 ...]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.dont_write_bytecode = True
from casillas import NOMBRES, Red, etiquetas_de_fen, recortes      # noqa: E402

QUADS = json.loads((Path(__file__).resolve().parents[1] / "calibrado/cuadros_fija.json").read_text())
guardado = torch.load(AQUI / "red_casillas.pt", map_location="cuda", weights_only=True)
redes = []
for estado in (guardado if isinstance(guardado, list) else [guardado.get("modelo", guardado) if isinstance(guardado, dict) else guardado]):
    r = Red().cuda().eval(); r.load_state_dict(estado); redes.append(r)


@torch.no_grad()
def leer(ruta):
    """-> probabilidades (64, 3) en el orden de NOMBRES"""
    X = torch.from_numpy(recortes(cv2.imread(str(ruta)), QUADS)).permute(0, 3, 1, 2).float().div(255).cuda()
    return (sum(r(torch.rot90(X, k, (2, 3))).softmax(1) for r in redes for k in range(4)) / (4 * len(redes))).cpu().numpy()


if __name__ == "__main__":
    args, bien, total, ocup_bien, ocup = sys.argv[1:], 0, 0, 0, 0
    while args:
        foto = args.pop(0)
        fen = args.pop(0) if args and "/" in args[0] and not args[0].endswith(".jpg") else None
        p = leer(foto)
        clase = p.argmax(1)
        visto = {NOMBRES[i]: "blanca" if c == 1 else "negra" for i, c in enumerate(clase) if c}
        linea = f"{Path(foto).name:28s}"
        if fen:
            y = etiquetas_de_fen(fen)
            mal = [(NOMBRES[i], ["vacia", "blanca", "negra"][y[i]], ["vacia", "blanca", "negra"][clase[i]], round(float(p[i].max()), 2)) for i in range(64) if clase[i] != y[i]]
            bien += 64 - len(mal); total += 64; ocup += int((y > 0).sum()); ocup_bien += int(((clase == y) & (y > 0)).sum())
            linea += f" {64 - len(mal)}/64 | confianza minima {p.max(1).min():.2f}" + (f" | fallos (casilla, real, visto, prob): {mal[:6]}" if mal else "")
        else:
            linea += f" {visto}"
        print(linea)
    if total:
        print(f"TOTAL: {bien}/{total} casillas ({100 * bien / total:.1f} %) | de las ocupadas {ocup_bien}/{ocup}")
