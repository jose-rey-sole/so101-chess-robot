#!/usr/bin/env python3
"""Modelo GP (nucleo RBF) de la compensacion por casilla a partir de los parches aprendidos (comp_destino_vs.json).
  ./py.sh control/gp_parches.py            # validacion cruzada (dejando una casilla fuera) y siguientes casillas recomendadas (aprendizaje activo: mayor incertidumbre)"""
import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control"))
from so101_kin import load_config
import pick_place_real as P

def kern(A, B, ls, var): d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1); return var * np.exp(-0.5 * d / ls ** 2)

def load():
    cfg = load_config(); board = P.Board(cfg, "black"); j = json.load(open(ROOT / "reports/phase5_handeye/comp_destino_vs.json"))
    pts = {k: v for k, v in j.items() if isinstance(v, list) and len(v) == 2 and len(k) == 2 and k[0] in "abcdefgh"}
    allsq = [f"{f}{r}" for f in "abcdefgh" for r in range(1, 9)]
    xy = lambda n: np.array(board.square_center(n)[:2]) * 1000
    return pts, allsq, xy

def fit_predict(Xtr, Ytr, Xte, ls=150.0, var=100.0, noise=1.5 ** 2):
    mu = Ytr.mean(0); K = kern(Xtr, Xtr, ls, var) + noise * np.eye(len(Xtr)); Ks = kern(Xte, Xtr, ls, var); pred = mu + Ks @ np.linalg.solve(K, Ytr - mu)
    v = var - np.einsum("ij,ji->i", Ks, np.linalg.solve(K, Ks.T)); return pred, np.sqrt(np.maximum(v, 0))

if __name__ == "__main__":
    pts, allsq, xy = load(); names = sorted(pts); X = np.array([xy(n) for n in names]); Y = np.array([pts[n] for n in names])
    print(f"{len(names)} parches: {names}")
    for ls in (100, 150, 250):
        e = [np.linalg.norm(fit_predict(X[np.arange(len(X)) != i], Y[np.arange(len(X)) != i], X[i:i + 1], ls)[0][0] - Y[i]) for i in range(len(X))]
        print(f"  GP ls={ls}: error medio dejando una casilla fuera {np.mean(e):.1f} mm (max {np.max(e):.1f})")
    cand = [s for s in allsq if s not in pts]; Xc = np.array([xy(n) for n in cand]); _, sd = fit_predict(X, Y, Xc, 150)
    order = np.argsort(-sd)[:8]; print("siguientes casillas por INCERTIDUMBRE (aprendizaje activo):", [(cand[i], round(float(sd[i]), 1)) for i in order])
