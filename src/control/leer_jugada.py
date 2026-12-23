#!/usr/bin/env python3
"""Prueba EN SECO (no mueve el robot): lee el tablero con la camara fija y dice que jugada legal explica el cambio respecto a una posicion (FEN; por defecto la inicial).
  ./py.sh control/leer_jugada.py [--fen "..."]"""
import sys, argparse, chess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partida as P
ap = argparse.ArgumentParser(); ap.add_argument("--fen"); a = ap.parse_args(); b = chess.Board(a.fen) if a.fen else chess.Board()
obs = P.leer_ocupacion(); esp = P.ocupacion_esperada(b); dif = {k: (esp[k], obs[k]) for k in esp if esp[k] != obs[k]}
print("casillas distintas de la posicion de partida (esperado, visto):", dif or "ninguna")
m, mot = P.inferir_jugada(b, obs); print("JUGADA:", b.san(m) if m else f"(ninguna) {mot}")
if m: b.push(m); print("FEN despues:", b.fen())
