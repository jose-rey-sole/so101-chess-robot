#!/usr/bin/env python3
"""Movimientos de medicion para que el gemelo se parezca mas al robot: tres posturas altas y, en cada una, un barrido de
0,5 a 8 Hz y un vaiven lento en base, hombro, codo y muneca. Desde la carpeta del juego:
  ./py.sh src/aprendizaje/excitar.py             # revisa los planes; no mueve
  ./py.sh src/aprendizaje/excitar.py --gemelo    # entera en el MuJoCo con la dinamica medida
  ./py.sh src/aprendizaje/excitar.py --go        # MUEVE EL ROBOT: brazo en PARK, SIN piezas negras, mano en la fuente
  añade --solo descargado (o cargado / medio) para una sola postura"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "calibrado"), str(Path(__file__).resolve().parents[1] / "control")]
import chess              # noqa: E402
import plan_mover as M    # noqa: E402

POSTURAS = [("cargado", "e3", 112.0), ("medio", "e5", 112.0), ("descargado", "e8", 85.0)]
JUNTAS = ["base", "hombro", "codo", "muneca"]
BLANCAS = {chess.square_name(s): {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}[p.piece_type]
           for s, p in chess.Board().piece_map().items() if p.color == chess.WHITE}
AMAX, AMPLITUD = 15.0, np.radians(1.5)              # rad/s2 y rad: la amplitud baja al subir la frecuencia


def suave(n, borde=100):
    x = np.minimum(1.0, np.minimum(np.arange(n), n - 1 - np.arange(n)) / borde)
    return x * x * (3 - 2 * x)


def barrido(seg=20.0, f0=0.5, f1=8.0):
    t = np.arange(int(seg * 100)) / 100
    f = f0 * (f1 / f0) ** (t / seg)
    fase = 2 * np.pi * np.cumsum(f) / 100
    return suave(len(t)) * np.minimum(AMPLITUD, AMAX / (2 * np.pi * f) ** 2) * np.sin(fase)


def vaiven_lento(ciclos=3, periodo=4.0, amplitud=np.radians(2.0)):
    t = np.arange(int(ciclos * periodo * 100)) / 100
    triangulo = 2 / np.pi * np.arcsin(np.sin(2 * np.pi * t / periodo))
    return suave(len(t), 50) * amplitud * triangulo


def planificar(casilla, alto):
    _, col = M.columna(casilla, 43.0, alto)
    arriba = col[-1]
    camino = M.desde_park(arriba)
    holgura, quien = M.viaje_libre(M.temporizar(camino, M.V_REVISION, M.RAMPA_REVISION), BLANCAS, casilla)
    if holgura < M.HOLGURA_LADO:
        raise M.SinPlan(f"hacia {casilla} paso a {holgura:.1f} mm de la pieza de {quien}")
    ida, vuelta = M.temporizar(camino), M.temporizar(camino[::-1])
    trozos, etiquetas = [np.zeros((50, 5))], [np.zeros(50, int)]
    n = 0
    for j in range(len(JUNTAS)):
        for senal in (barrido(), vaiven_lento()):
            n += 1
            e = np.zeros((len(senal), 5)); e[:, j] = senal
            trozos += [e, np.zeros((60, 5))]; etiquetas += [np.full(len(senal), n), np.zeros(60, int)]
    exc_arriba = np.vstack(trozos); seg_arriba = np.concatenate(etiquetas)
    _, park = M.salida_park()
    antes = np.vstack([M.C.q_de_raw(park)[None], ida])
    despues = np.vstack([vuelta, np.repeat(vuelta[-1:], 40, 0)])
    q = np.vstack([antes, np.repeat(arriba[None], len(exc_arriba), 0), despues])
    exc = np.vstack([np.zeros((len(antes), 5)), exc_arriba, np.zeros((len(despues), 5))])
    seg = np.concatenate([np.zeros(len(antes), int), seg_arriba, np.zeros(len(despues), int)])
    return dict(q=q, exc=exc, seg=seg, play_raw=park, fin_raw=park)


def nombre_segmento(n):
    return f"{JUNTAS[(n - 1) // 2]} {'barrido' if n % 2 else 'vaiven'}"


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--gemelo", action="store_true")
    ap.add_argument("--solo", choices=[p[0] for p in POSTURAS])
    a = ap.parse_args()
    posturas = [p for p in POSTURAS if a.solo in (None, p[0])]
    planes = {n: planificar(c, h) for n, c, h in posturas}
    for n, c, h in posturas:
        print(f"{n:11s} sobre {c} a {h:.0f} mm: {len(planes[n]['q']) / 100:.0f} s | carga del hombro {M.carga_hombro(planes[n]['q'][len(planes[n]['q']) // 2]):.2f} Nm")
    if not (a.go or a.gemelo):
        print("COMPROBACION (sin mover). Anade --go para ejecutar.")
        return
    # las pruebas en el gemelo van aparte: no deben mezclarse con las medidas del robot
    base = AQUI / ("gemelo/pruebas" if a.gemelo else "datos") / f"excita_{time.strftime('%Y%m%d_%H%M%S')}"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for n, c, h in posturas:
        carpeta = base / n; carpeta.mkdir(parents=True, exist_ok=True)
        np.savez(carpeta / "plan.npz", **planes[n])
        print(f"--- {n}: moviendo...", flush=True)
        p = subprocess.run(["/usr/bin/python3", str(AQUI / "excitar_run.py"), str(carpeta / "plan.npz"), str(carpeta)]
                           + (["--gemelo"] if a.gemelo else []), capture_output=True, text=True, env=env)
        (carpeta / "salida.txt").write_text(p.stdout + p.stderr)
        linea = [l for l in p.stdout.splitlines() if l.startswith("RESULTADO ")]
        if p.returncode or not linea:
            raise SystemExit("FALLO, paro todo (el brazo puede quedar sostenido):\n" + (p.stdout + p.stderr)[-800:])
        r = json.loads(linea[0][10:])
        print(f"    {r['estado']} | {r['segundos']:.0f} s | {r['temp_C']:.0f} C | apagados: "
              + (", ".join(f"{nombre_segmento(int(k))} ({v})" for k, v in r["apagados"].items()) or "ninguno"), flush=True)
        if r["estado"] != "completa" or not r["en_park"] or r["caliente"]:
            raise SystemExit("Paro aqui (corte, brazo fuera de PARK o caliente).")
    print("datos en", base)


if __name__ == "__main__":
    main()
