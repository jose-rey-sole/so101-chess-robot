#!/usr/bin/env python3
"""Junta TODA la data de la partida guardada en una carpeta ordenada y un .zip. Solo lee.
  env -u PYTHONPATH /usr/bin/python3 src/aprendizaje/exportar.py [nombre]"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import revisar_partida as RP           # noqa: E402  (mide cada movimiento)
from control_run import a_rad          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JUNTAS = ["base", "hombro", "codo", "muneca", "giro"]


def serie(carpeta, destino):
    """el movimiento muestra a muestra (100 Hz): plan, orden enviada y lo que midio cada servo"""
    d = dict(np.load(carpeta / "plan.npz")); x = dict(np.load(sorted(carpeta.glob("curso_fino_*.npz"))[-1]))
    campos = [("pos_cuentas", 0), ("vel", 1), ("carga", 2), ("voltaje_dV", 3), ("temp_C", 4), ("corriente_mA", 5)]
    q = np.degrees(np.array([a_rad(a) for a in x["lectura"][:, :, 0]]))
    with destino.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "muestra"] + [f"plan_{j}_deg" for j in JUNTAS] + [f"medido_{j}_deg" for j in JUNTAS]
                   + [f"orden_{j}_cuentas" for j in JUNTAS] + [f"{n}_{j}" for n, _ in campos for j in JUNTAS])
        for i, k in enumerate(x["k"]):
            w.writerow([f"{x['t'][i]:.4f}", int(k)] + [f"{v:.3f}" for v in np.degrees(d["q"][k])] + [f"{v:.3f}" for v in q[i]]
                       + [int(v) for v in x["orden"][i]] + [f"{x['lectura'][i, j, c]:g}" for _, c in campos for j in range(5)])
    return dict(atraso_max=int(np.abs(x["orden"] - x["lectura"][:, :, 0]).max()), corriente_max_mA=float(x["lectura"][:, :, 5].max()),
                temp_max_C=float(np.median(x["lectura"][:, :, 4], axis=0).max()))


def main():
    st = json.loads((ROOT / "reports/partida_estado.json").read_text())
    partidas = [c for c in st.get("carpetas", [])]
    nombre = sys.argv[1] if len(sys.argv) > 1 else f"partida_{partidas[0]}"
    salida = AQUI / "exportado" / nombre
    for sub in ("series", "crudo", "fotos_tablero", "fotos_muneca", "registros"):
        (salida / sub).mkdir(parents=True, exist_ok=True)
    (salida / "partida.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    for c in partidas:
        origen = ROOT / "reports/partidas" / c
        for f in origen.iterdir():
            if f.suffix == ".jpg" or f.suffix == ".png":
                shutil.copy(f, salida / "fotos_tablero" / f"{c}_{f.name}")
            elif f.is_file():
                shutil.copy(f, salida / ("partida.pgn" if f.name == "partida.pgn" else f"registros/{c}_{f.name}"))
    movimientos = []
    for carpeta in sorted((Path(__file__).resolve().parents[1] / "calibrado/partidas").glob("2*")):
        if not (carpeta / "plan.npz").exists() or not list(carpeta.glob("curso_fino_*.npz")):
            continue
        d = np.load(carpeta / "plan.npz")
        if "meta" in d.files and json.loads(str(d["meta"]))["partida"] in partidas:
            movimientos.append(carpeta)
    filas = []
    for n, carpeta in enumerate(movimientos, 1):
        m = RP.medir(carpeta)
        meta = m["meta"]
        etiqueta = f"{n:02d}_{meta['jugada'].replace('->', '-').replace(':', '')}"
        extra = serie(carpeta, salida / "series" / f"{etiqueta}.csv")
        shutil.copytree(carpeta, salida / "crudo" / etiqueta, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.jpg"))
        for f in carpeta.glob("*.jpg"):
            if f.stat().st_size:
                shutil.copy(f, salida / "fotos_muneca" / f"{etiqueta}_{f.name}")
        filas.append(dict(n=n, hora=meta["hora"], jugada=meta["jugada"], pieza=meta["pieza"], a_la_caja=meta.get("caja", False),
                          duracion_s=round(m["seg"], 1), vibracion_pico_deg=round(m["pico"], 2), donde=m["donde"],
                          desvio_medio_mm=round(m["desvio"], 2), desvio_p95_mm=round(m["p95"], 2), **extra, estado=m["estado"], serie=f"{etiqueta}.csv"))
    with (salida / "movimientos.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader(); w.writerows(filas)
    (salida / "LEEME.txt").write_text(f"""Partida {partidas[0]}: {st.get('resultado')}, {len(st['jugadas'])} medias jugadas. Exportada {time.strftime('%F %T')}.
movimientos.csv  una fila por movimiento del brazo (duracion, vibracion, desvio del plan, atraso, corriente, temperatura)
series/          cada movimiento a 100 Hz: plan, medido, orden y registros de los servos
crudo/           los .npz originales (plan con sus eventos y metadatos, y lo grabado)
fotos_tablero/   camara fija tras cada jugada      fotos_muneca/  camara de la pinza al mirar antes de agarrar o soltar
registros/       el texto de la terminal y las observaciones de cada tramo      partida.pgn  la partida
Vibracion en grados: amplitud de la parte rapida del error (la que usaba el freno). Desvio: punta contra el plan, segun encoders.
""", encoding="utf-8")
    zip_ = shutil.make_archive(str(salida), "zip", salida.parent, salida.name)
    v = np.array([f["vibracion_pico_deg"] for f in filas]); dur = np.array([f["duracion_s"] for f in filas])
    cortados = sum(f["estado"] != "completa" for f in filas)
    print(f"carpeta: {salida}\nzip    : {zip_} ({Path(zip_).stat().st_size / 1e6:.0f} MB)")
    print(f"{len(filas)} movimientos del brazo ({sum(f['a_la_caja'] for f in filas)} piezas a la caja) | {cortados} cortados | brazo en movimiento {dur.sum() / 60:.1f} min")
    print(f"duracion tipica {np.median(dur):.0f} s | vibracion tipica {np.median(v):.2f} deg, peor {v.max():.2f} | {int((v > 0.5).sum())} pasaron de 0,5 deg")
    print(f"desvio medio tipico {np.median([f['desvio_medio_mm'] for f in filas]):.1f} mm | atraso max {max(f['atraso_max'] for f in filas)} de 200 | temperatura max {max(f['temp_max_C'] for f in filas):.0f} C")
    print("peores:", " | ".join(f"{f['jugada']} {f['vibracion_pico_deg']:.2f} ({f['donde']})" for f in sorted(filas, key=lambda x: -x["vibracion_pico_deg"])[:6]))
    print("por fase (pico medio):", {d: round(float(np.mean([f["vibracion_pico_deg"] for f in filas if f["donde"] == d])), 2) for d in sorted({f["donde"] for f in filas})},
          "| veces que el peor momento cayo ahi:", {d: sum(f["donde"] == d for f in filas) for d in sorted({f["donde"] for f in filas})})


if __name__ == "__main__":
    main()
