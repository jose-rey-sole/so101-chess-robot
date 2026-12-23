#!/usr/bin/env python3
"""Cuanto hay que mover el tablero hacia +Y (lejos del robot) para que sean alcanzables las filas 8 y 7 sin perder la fila 1: para cada desplazamiento D simula (sin mover el robot) una muestra de casillas con el parche del modelo evaluado en la posicion
mundial NUEVA. Restaura config.yaml y comp_destino_vs.json al terminar (aunque falle)."""
import sys, json, re, subprocess, shutil
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control"))
CFG = ROOT.parent / "configs/config.yaml"; PAT = ROOT / "reports/phase5_handeye/comp_destino_vs.json"; cfg0 = CFG.read_text(); pat0 = PAT.read_text()
pm = json.load(open(ROOT / "reports/phase5_handeye/parches_medidos_posicion.json"))["puntos"]; names = sorted(pm); X = np.array([pm[n]["xy_mm"] for n in names]); Y = np.array([pm[n]["patch"] for n in names], float)
from gp_parches import fit_predict
def modelo(Xte):
    A = np.c_[X / 100.0, np.ones(len(X))]; W, *_ = np.linalg.lstsq(A, Y, rcond=None); res = Y - A @ W; pg, _ = fit_predict(X, res, Xte, ls=120.0, var=16.0, noise=1.0); return np.c_[Xte / 100.0, np.ones(len(Xte))] @ W + pg
muestra = sys.argv[1].split(",") if len(sys.argv) > 1 else "a8 c8 d8 f8 g8 h8 b7 c7 d7 e7 f7 a1 c1 d1 e1 g1 h1 d2 h2".split()
ds = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 6, 10, 14, 18, 22]
try:
    import yaml; from so101_kin import load_config; import pick_place_real as P
    for D in ds:
        m = re.search(r"a1_corner_xy_m: \[([-\d.]+), ([-\d.]+)\]", cfg0); x0, y0 = float(m.group(1)), float(m.group(2))
        CFG.write_text(cfg0.replace(m.group(0), f"a1_corner_xy_m: [{x0:.5f}, {y0 + D / 1000.0:.5f}]"))
        cfg = yaml.safe_load(CFG.read_text()); b = P.Board(cfg, "black"); allsq = [f"{f}{r}" for f in "abcdefgh" for r in range(1, 9)]
        pred = modelo(np.array([np.array(b.square_center(n)[:2]) * 1000 for n in allsq])); pj = json.loads(pat0)
        for n, p in zip(allsq, pred): pj[n] = [round(float(p[0]), 1), round(float(p[1]), 1)]
        PAT.write_text(json.dumps(pj)); ok, no = [], []
        for sq in muestra:
            r = subprocess.run([str(ROOT / "py.sh"), "control/barrido_punta.py", sq, "--fija", "x", "--metodo", "tablero"], cwd=ROOT, capture_output=True, text=True).stdout
            (ok if "simulacion OK" in r else no).append(sq)
        print(f"D=+{D:g} mm: alcanzables {len(ok)}/{len(muestra)} | NO: {' '.join(no) if no else 'ninguna'}", flush=True)
finally:
    CFG.write_text(cfg0); PAT.write_text(pat0); print("config.yaml y comp_destino_vs.json restaurados")
