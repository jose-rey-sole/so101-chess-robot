#!/usr/bin/env python3
"""Compara la ocupacion ESPERADA (FEN reconstruido) con la VISTA por el detector actual (resta de fondo) en cada foto. Imprime casillas discordantes por foto."""
import sys, json
from pathlib import Path
import numpy as np, cv2, chess
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "vision_yolo"))
import ocupacion as O
from replay_games import replay
def esperado(fen):
    b = chess.Board(fen); return {chess.square_name(s): (None if b.piece_at(s) is None else ("B" if b.piece_at(s).color else "N")) for s in chess.SQUARES}
def main():
    res = {}; ses = sorted(x for x in (ROOT / "reports/partidas").iterdir() if x.is_dir())
    def lattice_de(s):                       # el lattice que usaba la sesion s = el respaldo 'lattice_anterior' de la SIGUIENTE sesion que recalibro (o el global si es la ultima)
        for t in ses[ses.index(s) + 1:]:
            if (t / "lattice_anterior.npy").exists(): return t / "lattice_anterior.npy"
        return ROOT / "reports/phase5_handeye/lattice_fija_px.npy"
    for s in ses:
        if not (s / "registro.txt").exists(): continue
        ev, ok = replay(s)
        if not ev: continue
        O.LAT = lattice_de(s)
        if (s / "tablero_vacio.png").exists(): O.REF = s / "tablero_vacio.png"
        else: O.REF = ROOT / "reports/phase5_handeye/tablero_vacio.png"
        for p, fen, ply, kind in ev:
            img = cv2.imread(str(p)); occ, _ = O.ocupacion_por_casilla(img); e = esperado(fen)
            bad = {k: (e[k], occ[k]) for k in e if e[k] != occ[k]}
            res[str(p.relative_to(ROOT))] = dict(fen=fen, ply=ply, kind=kind, discordantes=bad)
            print(f"{s.name} {p.name:24s} discordantes={len(bad):2d} {dict(list(bad.items())[:6])}", flush=True)
    json.dump(res, open(ROOT / "vision_yolo/validacion.json", "w"), indent=1)
    n = [len(v["discordantes"]) for v in res.values()]; print("fotos:", len(n), "| perfectas:", sum(x == 0 for x in n), "| <=2:", sum(x <= 2 for x in n))
main()
