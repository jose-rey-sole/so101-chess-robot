#!/usr/bin/env python3
"""Informe de alcanzabilidad: que cuadros del tablero se pueden agarrar y con que inclinacion minima de la pinza.

    python reach_report.py                # tabla para peon y rey
    python reach_report.py --piece queen

Cada celda = inclinacion minima (grados respecto a la vertical, hacia afuera) con IK factible tanto en el agarre
como en la altura de aproximacion y con margen a los limites articulares. '--' = inalcanzable top-down.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config, HERE
from chess_board import Board, FILES
from tasks import plan_pick_place


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", nargs="*", default=["pawn", "king"])
    a = ap.parse_args()
    cfg = load_config()
    kin = SO101Kin(cfg=cfg)
    board = Board(cfg)
    info = json.load(open(HERE.parents[1] / "hardware/model/pieces_info.json"))
    for kind in a.piece:
        h = info[kind]["height_m"]
        print(f"\n=== {kind} (alto {h*1000:.0f} mm) — inclinacion minima [deg] para agarrar+aproximar ===")
        print("    " + "  ".join(f"{f:>3s}" for f in FILES))
        for r in range(8, 0, -1):
            row = []
            for f in FILES:
                c = board.square_center(f + str(r))
                try:
                    _, i = plan_pick_place(kin, board, cfg, c[:2], c[:2], h, c, (0, 0, -1))
                    row.append(f"{i['tilt_deg']:3.0f}")
                except RuntimeError:
                    row.append(" --")
            print(f"{r}   " + "  ".join(row))


if __name__ == "__main__":
    main()
