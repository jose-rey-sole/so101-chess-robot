#!/usr/bin/env python3
"""De la partida exportada: como quedo cada agarre, cuanto tarda el brazo en asentarse y en que se va el tiempo. Solo lee.
  env -u PYTHONPATH /usr/bin/python3 src/aprendizaje/analizar_agarre.py [carpeta_exportada]"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dinamica"))
import curso as K              # noqa: E402
from control_run import a_rad  # noqa: E402

AQUI = Path(__file__).resolve().parent
EXP = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI / "exportado/partida_20261208_victoria"
Rg = K.Rigido()
BAJADA_FINAL = 110              # muestras del ultimo tramo de bajada (1,1 s)
MOMENTOS = (0, 20, 40, 60, 100, 150, 200)


def pinzas_por_carpeta():
    out = {}
    for f in sorted((EXP / "registros").glob("*_registro.txt")):
        c = f.name.replace("_registro.txt", "")
        out[c] = [(m.group(1), float(m.group(2)), m.group(3)) for l in f.read_text(errors="replace").splitlines()
                  if re.match(r"^\d\d:\d\d:\d\d ", l) and (m := re.search(r"FASE soltar en (\S+): la pinza iba en ([\d.]+) mm -> (\S+)", l))]
    return out


def main():
    pinzas = pinzas_por_carpeta()
    usadas = {c: 0 for c in pinzas}
    filas, asienta = [], {m: [] for m in MOMENTOS}
    tiempos = {}
    for carpeta in sorted((EXP / "crudo").iterdir()):
        d = dict(np.load(carpeta / "plan.npz")); x = dict(np.load(sorted(carpeta.glob("curso_fino_*.npz"))[-1]))
        meta = json.loads(str(d["meta"])); ev = json.loads(str(d["eventos"]))
        hechos = json.loads((carpeta / "informe.json").read_text())
        p = meta["partida"]
        gap = pinzas.get(p, [])[usadas[p]] if p in usadas and usadas[p] < len(pinzas[p]) else (None, None, "?")
        usadas[p] = usadas.get(p, 0) + 1
        # la referencia que se siguio = plan + correccion aprendida (viajes) + correccion de camara/mapa (bajadas)
        ref = d["q"] + (d["corr"] if "corr" in d else 0)
        mirar = [e for e in ev if e["tipo"] == "mirar"]
        for e, h in zip(mirar, hechos):
            dq = np.array(e["jinv"]) @ (d["R_tablero"] @ np.array(h["puesto_mm"]))
            n = e["fin"] - e["aplicar"]
            peso = np.minimum(1.0, np.minimum(np.arange(n) / 90, (n - np.arange(n)) / 90))
            ref[e["aplicar"]:e["fin"]] += (peso * peso * (3 - 2 * peso))[:, None] * dq
        q = np.zeros_like(ref); q[x["k"]] = np.array([a_rad(a) for a in x["lectura"][:, :, 0]])

        def error(k):
            J = Rg.punta(ref[k], np.zeros(5))[2]
            return J @ (q[k - 3:k + 1].mean(0) - ref[k]) * 1000

        bajada = BAJADA_FINAL if mirar[0]["aplicar"] - mirar[0]["foto"] == 25 else 80          # tiempos nuevos: 0,8 s
        for i, e in enumerate(mirar):
            t0 = e["aplicar"] + bajada
            for m in MOMENTOS:
                if t0 + m < e["fin"] - 180 and t0 + m <= x["k"][-1]:
                    asienta[m].append(float(np.linalg.norm(error(t0 + m))))
        k_cierra = next(e["k"] for e in ev if e["tipo"] == "apretar")
        err = error(k_cierra)
        h0 = hechos[0]
        filas.append(dict(jugada=meta["jugada"], pieza=meta["pieza"], gap=gap[1], con=gap[2], lado=float(np.hypot(err[0], err[1])),
                          alto=float(err[2]), fuente=h0["fuente"], corr=float(np.linalg.norm(h0["puesto_mm"]))))
        # reparto del tiempo
        m0 = mirar[0]
        partes = dict(ir=m0["foto"] - 55 - 90, bajar=90 + 80 + BAJADA_FINAL, agarrar=m0["fin"] - 180 - (m0["aplicar"] + BAJADA_FINAL), subir=180)
        if len(mirar) > 1:
            m1 = mirar[1]
            partes.update(llevar=m1["foto"] - 55 - 90 - m0["fin"], bajar2=90 + 80 + BAJADA_FINAL, soltar=m1["fin"] - 180 - (m1["aplicar"] + BAJADA_FINAL),
                          subir2=180, volver=len(ref) - m1["fin"])
        else:
            partes.update(llevar=len(ref) - m0["fin"])
        if len(mirar) > 1:
            for k_, v in partes.items():
                tiempos.setdefault(k_, []).append(v / 100)

    g = np.array([f["gap"] for f in filas if f["gap"]])
    print(f"=== AGARRE ({len(filas)} movimientos) | abertura de la pinza al soltar: mediana {np.median(g):.1f} mm, de {g.min():.1f} a {g.max():.1f}")
    print("por pieza:", {p: (round(float(np.median([f["gap"] for f in filas if f["pieza"] == p and f["gap"]])), 1),
                             round(float(min(f["gap"] for f in filas if f["pieza"] == p and f["gap"])), 1),
                             sum(f["pieza"] == p for f in filas)) for p in sorted({f["pieza"] for f in filas})}, " (mediana, minima, veces)")
    vacias = [f for f in filas if f["con"] == "VACIA"]
    print("VACIAS:", [(f["jugada"], f["pieza"]) for f in vacias] or "ninguna")
    raro = sorted((f for f in filas if f["gap"]), key=lambda f: f["gap"])[:6]
    print("mas cerradas (agarre justo):", [(f["jugada"], f["pieza"], f["gap"]) for f in raro])
    lado = np.array([f["lado"] for f in filas]); alto = np.array([f["alto"] for f in filas])
    print(f"punta al cerrar, contra la referencia: de lado mediana {np.median(lado):.1f} mm (p90 {np.percentile(lado, 90):.1f}, max {lado.max():.1f}) | altura mediana {np.median(alto):+.1f} mm (de {alto.min():+.1f} a {alto.max():+.1f})")
    print("peores de lado:", [(f["jugada"], f["pieza"], round(f["lado"], 1), f["fuente"]) for f in sorted(filas, key=lambda f: -f["lado"])[:6]])
    print("con que se corrigio antes de agarrar:", {s: sum(f["fuente"] == s for f in filas) for s in sorted({f["fuente"] for f in filas})})
    print("\n=== ASENTAMIENTO (error de la punta tras llegar abajo, mm)")
    for m in MOMENTOS:
        if asienta[m]:
            a = np.array(asienta[m]); print(f"  a los {m / 100:4.1f} s: mediana {np.median(a):.1f} | p90 {np.percentile(a, 90):.1f}  ({len(a)} paradas)")
    print("\n=== TIEMPO de una jugada normal (mediana, s)")
    tot = 0
    for k_, v in tiempos.items():
        print(f"  {k_:8s} {np.median(v):5.2f}"); tot += np.median(v)
    print(f"  total    {tot:5.2f}")
    (AQUI / "agarres.json").write_text(json.dumps(filas, indent=1))


if __name__ == "__main__":
    main()
