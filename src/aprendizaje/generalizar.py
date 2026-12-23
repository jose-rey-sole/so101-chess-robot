#!/usr/bin/env python3
"""¿Lo aprendido en unas casillas sirve en otras? Ajusta una regla (correccion = f(velocidad, aceleracion y sentido del
plan)) con las correcciones aprendidas en el robot y la prueba en movimientos NUNCA practicados, alternando sin / con.
  env -u PYTHONPATH /usr/bin/python3 generalizar.py plan_x.npz [plan_y.npz] [--gemelo]       sin --gemelo MUEVE EL ROBOT"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

import ilc as I

AQUI = Path(__file__).resolve().parent
LEJOS = (-10, -5, 0, 5, 10, 15, 20)             # muestras de 10 ms antes y despues en las que se mira el plan


def mover(x, n):
    y = np.roll(x, -n)
    if n > 0:
        y[-n:] = 0
    elif n < 0:
        y[:-n] = 0
    return y


def rasgos(plan, j):
    v = np.gradient(plan[:, j], 0.01)
    a = np.gradient(v, 0.01)
    s = np.zeros(len(plan))                      # sentido de la friccion, como en el control
    for k in range(1, len(plan)):
        s[k] = np.clip(s[k - 1] + (plan[k, j] - plan[k - 1, j]) / np.radians(0.25), -1, 1)
    return np.array([mover(v, n) for n in LEJOS] + [a / 10, mover(a, 10) / 10, s * np.radians(1)]).T


def ajustar(aprendidos, cresta=1e-2):
    W = []
    for j in range(5):
        X = np.vstack([rasgos(p, j) * I.mascara(p)[:, None] for p, _ in aprendidos])
        y = np.concatenate([c[:, j] for _, c in aprendidos])
        W.append(np.linalg.solve(X.T @ X + cresta * np.eye(X.shape[1]), X.T @ y))
    return W


def predecir(W, plan):
    c = np.array([rasgos(plan, j) @ W[j] for j in range(5)]).T
    return np.clip(I.pasabajo(c) * I.mascara(plan)[:, None], -I.TOPE, I.TOPE)


def aprendidos_del_robot():
    out = []
    for casilla in ("e5", "a8"):
        carpeta = Path(sorted(glob.glob(str(AQUI / f"ilc/real_{casilla}_*")))[-1])
        out.append((np.load(AQUI / f"ilc/plan_{casilla}.npz")["q"], np.load(carpeta / "aprendido.npz")["c"]))
    return out


def main():
    gemelo = "--gemelo" in sys.argv
    planes = [a for a in sys.argv[1:] if a != "--gemelo"]
    datos = aprendidos_del_robot()
    W = ajustar(datos)
    for (p, c), n in zip(datos, ("e5", "a8")):
        print(f"la regla reproduce lo aprendido en {n} con un error de {np.degrees(np.sqrt(((predecir(W, p) - c) ** 2).mean())):.2f} grados "
              f"(la correccion misma es de {np.degrees(np.sqrt((c ** 2).mean())):.2f})")
    (AQUI / "ilc/regla.json").write_text(json.dumps(dict(lejos=LEJOS, W=[w.tolist() for w in W])))
    base = AQUI / ("gemelo/pruebas" if gemelo else "ilc") / f"regla_{time.strftime('%H%M%S')}"
    for archivo in planes:
        nombre = Path(archivo).stem.replace("plan_", "")
        plan = np.load(archivo)["q"]
        c = predecir(W, plan)
        sin, con = [], []
        for i in range(1 if gemelo else 3):
            for lista, corr, et in ((sin, np.zeros_like(plan), "sin"), (con, c, "con")):
                _, r = I.correr(archivo, plan, corr, base / f"{nombre}_{et}_{i + 1}", gemelo)
                lista.append(r)
                if r["estado"] != "completa" or not r["en_park"] or r["temp_C"] >= 48:
                    raise SystemExit(f"Paro: {r['estado']}, en_park={r['en_park']}, {r['temp_C']} C")
        print(f"--- {nombre} (nunca practicado), correccion maxima {np.degrees(np.abs(c).max()):.1f} grados")
        for k, t in (("temblor_mm", "temblor"), ("desvio_mm", "se aparta del plan"), ("desvio_p95_mm", "peores desvios (p95)"), ("freno_grados", "freno (grados)")):
            s, n = [x[k] for x in sin], [x[k] for x in con]
            print(f"    {t:22s} sin {np.mean(s):.2f} ({min(s):.2f}-{max(s):.2f}) | con la regla {np.mean(n):.2f} ({min(n):.2f}-{max(n):.2f}) | {100 * (np.mean(n) / np.mean(s) - 1):+.0f} %")


if __name__ == "__main__":
    main()
