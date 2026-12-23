#!/usr/bin/env python3
"""Modelo del parche de compensacion en las 64 casillas a partir de las casillas MEDIDAS con el barrido (las que tienen 'historial_X' en comp_destino_vs.json): ajuste afin en (x,y) + GP (RBF) sobre el residuo.
Valida con 'dejar una fuera' (LOO) y, con --escribir, rellena las casillas NO medidas con la prediccion (las medidas no se tocan; se marca la semilla en 'semilla_modelo').
  ./py.sh control/modelo_parches.py [--escribir] [--ls 120]"""
import sys, json, argparse, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control"))
from so101_kin import load_config; import pick_place_real as P
from gp_parches import fit_predict
ap = argparse.ArgumentParser(); ap.add_argument("--escribir", action="store_true"); ap.add_argument("--ls", type=float, default=120.0); ap.add_argument("--var", type=float, default=16.0); ap.add_argument("--noise", type=float, default=1.0); ap.add_argument("--suavizar", action="store_true", help="con --escribir: sustituye TAMBIEN las casillas medidas por la prediccion suavizada (reduce el ruido de medida)"); a = ap.parse_args()
PATCH = ROOT / "reports/phase5_handeye/comp_destino_vs.json"; j = json.load(open(PATCH)); board = P.Board(load_config(), "black")
med = sorted(k[len("historial_"):] for k in j if k.startswith("historial_") and len(k) == 12); xy = lambda n: np.array(board.square_center(n)[:2]) * 1000.0
allsq = [f"{f}{r}" for f in "abcdefgh" for r in range(1, 9)]; X = np.array([xy(n) for n in med]); Y = np.array([j[n] for n in med], float)
def modelo(Xtr, Ytr, Xte):
    A = np.c_[Xtr / 100.0, np.ones(len(Xtr))]; W, *_ = np.linalg.lstsq(A, Ytr, rcond=None); res = Ytr - A @ W; pg, sd = fit_predict(Xtr, res, Xte, ls=a.ls, var=a.var, noise=a.noise ** 2)
    return np.c_[Xte / 100.0, np.ones(len(Xte))] @ W + pg, sd
print(f"{len(med)} casillas medidas: {med}")
err = []
for i, n in enumerate(med):
    m = np.arange(len(med)) != i; p, _ = modelo(X[m], Y[m], X[i:i + 1]); err.append(p[0] - Y[i]); print(f"  LOO {n}: medido {np.round(Y[i],1)} predicho {np.round(p[0],1)} error {np.round(err[-1],1)} ({np.hypot(*err[-1]):.1f} mm)")
err = np.array(err); print(f"error LOO: RMS {np.sqrt((err**2).sum(1).mean()):.1f} mm | maximo {np.hypot(err[:,0], err[:,1]).max():.1f} mm")
Xa = np.array([xy(n) for n in allsq]); pred, sd = modelo(X, Y, Xa); print("prediccion para el tablero (parche x,y; incertidumbre GP):")
for r in range(8, 0, -1): print(f"  rango {r}: " + "  ".join(f"{f}:({pred[allsq.index(f'{f}{r}')][0]:+5.1f},{pred[allsq.index(f'{f}{r}')][1]:+5.1f})" for f in "abcdefgh"))
if a.escribir:
    for n, p in zip(allsq, pred):
        if n not in med or a.suavizar: j[n] = [round(float(p[0]), 1), round(float(p[1]), 1)]
    j["semilla_modelo"] = f"casillas no medidas = afin + GP sobre {len(med)} medidas (LOO RMS {np.sqrt((err**2).sum(1).mean()):.1f} mm), 2026-11-15"; json.dump(j, open(PATCH, "w"), indent=1, ensure_ascii=False); print("escrito en", PATCH)
