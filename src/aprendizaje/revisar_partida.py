#!/usr/bin/env python3
"""Despues de jugar: cada movimiento grabado de una partida, del que peor salio al mejor. Solo lee.
  env -u PYTHONPATH /usr/bin/python3 src/aprendizaje/revisar_partida.py            # la ultima partida
  ... revisar_partida.py 20261208_150000    o    --todas"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dinamica"))
import curso as K              # noqa: E402
import curso_run as R          # noqa: E402
from control_run import a_rad  # noqa: E402

CALIB = Path(__file__).resolve().parents[1] / "calibrado"


def fase(eventos, k):
    """en que parte de la jugada cae la muestra k"""
    m = [e for e in eventos if e["tipo"] == "mirar"]
    if not m:
        return "viaje"
    if k < m[0]["foto"] - 100:
        return "yendo a la pieza"
    if k < m[0]["fin"]:
        return "agarrando"
    if len(m) < 2:
        return "llevandola a la caja"
    if k < m[1]["foto"] - 100:
        return "llevandola"
    return "soltando" if k < m[1]["fin"] else "volviendo"


def medir(carpeta):
    d = np.load(carpeta / "plan.npz")
    x = np.load(sorted(carpeta.glob("curso_fino_*.npz"))[-1])
    resumen = list(json.loads(sorted(carpeta.glob("curso_resumen_*.json"))[-1].read_text()).values())[0]
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    plan, k = d["q"], x["k"]
    q = np.array([a_rad(a) for a in x["lectura"][:, :, 0]])
    e = q - plan[k]
    Rg = K.Rigido()
    J = [Rg.punta(plan[i], np.zeros(5))[2] for i in k[::10]]
    desvio = np.array([np.linalg.norm(J[i // 10] @ e[i]) for i in range(len(e))]) * 1000
    mueve = np.abs(np.gradient(plan, axis=0)).max(1)[k] > 1e-4
    picos = [(float(np.degrees(R.vaiven(e[i - 60:i]))), int(k[i - 30])) for i in range(60, len(e) + 1, 3)]
    pico, donde = max(picos)
    return dict(meta=meta, carpeta=carpeta.name, estado=resumen, seg=len(k) / 100, pico=pico, donde=fase(json.loads(str(d["eventos"])), donde),
                desvio=float(desvio[mueve].mean()), p95=float(np.percentile(desvio[mueve], 95)))


def main():
    carpetas = [Path(c) for c in sorted(glob.glob(str(CALIB / "partidas/2*"))) if (Path(c) / "plan.npz").exists() and glob.glob(c + "/curso_fino_*.npz")]
    metas = {c: json.loads(str(np.load(c / "plan.npz")["meta"])) for c in carpetas if "meta" in np.load(c / "plan.npz").files}
    if not metas:
        raise SystemExit("Todavia no hay movimientos grabados con su plan.")
    cual = sys.argv[1] if len(sys.argv) > 1 else metas[max(metas)]["partida"]
    filas = [medir(c) for c, m in metas.items() if cual == "--todas" or m["partida"] == cual]
    print(f"partida {cual}: {len(filas)} movimientos | vibracion = lo que miraba el freno (antes cortaba en 0,5-1,0 grados)\n")
    print(f"{'jugada':14s} {'pieza':7s} {'dur':>5s}  {'vibracion':>9s}  {'donde':22s} {'se aparta (medio / p95 mm)':>26s}  estado")
    for f in sorted(filas, key=lambda x: -x["pico"]):
        m = f["meta"]
        print(f"{m['jugada']:14s} {m['pieza']:7s} {f['seg']:4.0f}s  {f['pico']:7.2f} g  {f['donde']:22s} {f['desvio']:11.1f} / {f['p95']:5.1f}        {f['estado']}")
    v = [f["pico"] for f in filas]
    print(f"\nvibracion tipica {np.median(v):.2f} g, peor {max(v):.2f} g | {sum(x > 0.5 for x in v)} de {len(v)} pasaron de 0,5 g | datos en {CALIB / 'partidas'}")


if __name__ == "__main__":
    main()
