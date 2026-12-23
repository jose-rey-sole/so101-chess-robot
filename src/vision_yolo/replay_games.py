#!/usr/bin/env python3
"""Reconstruye la posicion (FEN) de cada foto de la camara fija a partir de reports/partidas/*/registro.txt.
Eventos del registro:  'humano: <SAN>'  /  'ROBOT juega <SAN>: a->b'.  Fotos: posicion_inicial.png, NN_rev_antes.png (tras la jugada humana), NN_rev_despues.png (tras la del robot).
Salida: lista de (imagen, fen, sesion, turno, tipo). Las etiquetas se VALIDAN despues contra la ocupacion vista (build_dataset.py)."""
import re, sys, json
from pathlib import Path
import chess
ROOT = Path(__file__).resolve().parent.parent
def replay(sesion: Path):
    reg = (sesion / "registro.txt").read_text(errors="ignore").splitlines(); b = chess.Board(); out = []; ok = True
    if (sesion / "posicion_inicial.png").exists(): out.append((sesion / "posicion_inicial.png", b.fen(), 0, "inicial"))
    pend_robot = None
    for ln in reg:
        m = re.search(r"continuo la partida guardada: (.*)", ln)
        if m:
            try:
                for san in m.group(1).split(): b.push_san(san)
            except Exception: ok = False; break
            continue
        m = re.search(r"humano: (\S+)", ln)
        if m:
            try: b.push_san(m.group(1))
            except Exception: ok = False; break
            continue
        m = re.search(r"ROBOT juega (\S+):", ln)
        if m:
            tn = b.fullmove_number * 2 if b.turn == chess.BLACK else b.fullmove_number * 2 - 1
            for f, kind in (("rev_antes", "antes"),):
                p = sesion / f"{b.ply()+1:02d}_{f}.png"
                if p.exists(): out.append((p, b.fen(), b.ply(), kind))
            try: b.push_san(m.group(1))
            except Exception: ok = False; break
            p = sesion / f"{b.ply():02d}_rev_despues.png"; q = sesion / f"{b.ply()+1:02d}_rev_despues.png"
            for pp in (p, q):
                if pp.exists(): out.append((pp, b.fen(), b.ply(), "despues")); break
    return out, ok
if __name__ == "__main__":
    tot = 0
    for s in sorted((ROOT / "reports/partidas").iterdir()):
        if not (s / "registro.txt").exists(): continue
        o, ok = replay(s); tot += len(o); print(s.name, len(o), "ok" if ok else "REPLAY-FALLO", [x[0].name for x in o[:3]])
    print("fotos con FEN candidato:", tot)
