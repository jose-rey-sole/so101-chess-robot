#!/usr/bin/env python3
"""Mapa de ALCANZABILIDAD para agarrar en cada casilla (IK del punto de agarre z=30 y de un hover 40 mm por encima sobre el eje de la herramienta, cierre tangencial, margen 0.05 rad).
Imprime cada casilla al terminar (flush). Numero = inclinacion minima factible (deg); X = inalcanzable."""
import sys, json, numpy as np, time
sys.path.insert(0, "control")
from so101_kin import load_config, SO101Kin
import pick_place_real as P
cfg = load_config(); kin = SO101Kin(cfg=cfg); board = P.Board(cfg, "black"); q0 = np.radians([-95, -8.6, 2.5, 15.3, 1.1]); H = 0.040; Z = (float(sys.argv[2]) / 1000 if len(sys.argv) > 2 else 0.030)
DY = float(sys.argv[1]) / 1000 if len(sys.argv) > 1 else 0.0
res = {}; t0 = time.time()
for f in "abcdefgh":
    for r in range(1, 9):
        sq = f"{f}{r}"; c = np.array(board.square_center(sq)[:2]) + np.array([0.0, DY]); p = np.array([c[0], c[1], Z]); u = p[:2] / np.linalg.norm(p[:2]); xcl = np.array([-u[1], u[0], 0.0]); xcl = xcl if xcl[0] >= 0 else -xcl; best = None
        for tilt in (0, 5, 10, 15, 20, 25, 30, 35, 40):
            t = np.radians(tilt); zk = np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)]); ok = True
            for pp in (p, p - H * zk):
                q, inf = kin.ik_multi(pp, zk, xcl, q0=q0, tries=3, margin=0.05)
                if not inf["ok"]: ok = False; break
            if ok: best = tilt; break
        res[sq] = best; print(f"{sq}: radio {np.hypot(*(p[:2]))*1000:4.0f} mm -> {'X' if best is None else str(best)+' deg'}  ({time.time()-t0:.0f} s)", flush=True)
print("\nMAPA (inclinacion minima en grados; X = inalcanzable). Fila 8 arriba (junto al robot), fila 1 abajo; columnas a..h", flush=True)
print("       " + "    ".join("abcdefgh"), flush=True)
for r in range(8, 0, -1): print(f"  {r}   " + " ".join(("  X" if res[f'{f}{r}'] is None else f"{res[f'{f}{r}']:3d}") for f in "abcdefgh"), flush=True)
json.dump({k: v for k, v in res.items()}, open("reports/mapa_alcance.json", "w"))
