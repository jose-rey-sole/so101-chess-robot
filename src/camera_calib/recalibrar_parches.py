"""RECALIBRA los parches a partir de visitas (control/visita_casillas.py) SIN sobrescribir los actuales.

  parte geometrica = error de camara - error de encoders     (quita lo que el brazo no llego a asentar en la pausa)
  correccion       = geometrica - sesgo conocido del medidor  (medir_punta_esquinas frente a las medidas del 15-nov: (+0.11, -0.59) mm)
  ajuste afin en (x, y) sobre las casillas de entrenamiento, validado dejando una casilla fuera; parche nuevo = actual - correccion ajustada.

  ./py.sh camera_calib/recalibrar_parches.py 'reports/precision/visitas/*_train*.json' [--salida ...]"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control"))
from chess_board import Board; from so101_kin import load_config

ap = argparse.ArgumentParser(); ap.add_argument("visitas"); ap.add_argument("--sesgo", type=float, nargs=2, default=[0.11, -0.59])
ap.add_argument("--salida", default=str(ROOT / "reports/phase5_handeye/comp_destino_vs_recal.json")); a = ap.parse_args()
board = Board(load_config(), "black"); D = {}
for f in sorted(glob.glob(a.visitas)):
    for r in json.load(open(f)):
        if r.get("ok"): D.setdefault(r["casilla"], []).append((np.array([r["ex"], r["ey"]]), np.array(r["enc_mm"][:2])))
sq = sorted(D); X = np.array([np.r_[1.0, (board.square_center(s)[:2] * 1000 - [0, 225]) / 100] for s in sq])
G = np.array([np.mean([c - e for c, e in D[s]], 0) for s in sq]) - np.array(a.sesgo)
two = [s for s in sq if len(D[s]) >= 2]
d_raw = [np.linalg.norm(D[s][0][0] - D[s][1][0]) for s in two]; d_geo = [np.linalg.norm((D[s][0][0] - D[s][0][1]) - (D[s][1][0] - D[s][1][1])) for s in two]
print(f"casillas {len(sq)} | repeticion entre pasadas (mediana, mm): camara sola {np.median(d_raw):.2f} | camara - encoders {np.median(d_geo):.2f}")
for s, g in zip(sq, G): print(f"  {s}: correccion medida ({g[0]:+.2f}, {g[1]:+.2f}) mm")
fit = lambda Xa, Ga: np.linalg.lstsq(Xa, Ga, rcond=None)[0]
loo = lambda deg: float(np.sqrt(np.mean([np.sum((G[i] - X[i, :deg] @ fit(X[np.arange(len(sq)) != i, :deg], G[np.arange(len(sq)) != i])) ** 2) for i in range(len(sq))])))
e0 = float(np.sqrt(np.mean(np.sum(G ** 2, 1)))); l1, l3 = loo(1), loo(3)
print(f"RMS (mm) dejando una casilla fuera: sin corregir {e0:.2f} | solo desplazamiento constante {l1:.2f} | afin {l3:.2f}")
deg = 3 if l3 < l1 else 1; C = fit(X[:, :deg], G)
if min(l1, l3) >= e0: print("AVISO: ninguna correccion mejora al no corregir")
old = json.loads((ROOT / "reports/phase5_handeye/comp_destino_vs.json").read_text()); new = dict(old)
for f_ in "abcdefgh":
    for r_ in "12345678":
        s = f_ + r_
        if s in old: new[s] = (np.array(old[s], float) - np.r_[1.0, (board.square_center(s)[:2] * 1000 - [0, 225]) / 100][:deg] @ C).round(2).tolist()
Path(a.salida).write_text(json.dumps(new, indent=1, ensure_ascii=False))
print(f"modelo {'afin' if deg == 3 else 'constante'}: coeficientes (1, x/100, y/100) -> {np.round(C, 2).tolist()}\nparches nuevos en {a.salida} (los actuales no se tocan)")
