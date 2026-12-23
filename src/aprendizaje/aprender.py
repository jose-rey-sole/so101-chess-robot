#!/usr/bin/env python3
"""Aprende EN EL ROBOT como ir sobre una casilla vibrando menos. Optuna propone la forma del movimiento, el brazo lo
prueba sin agarrar nada y el coste penaliza la vibracion que miden sus encoders. El control sigue siendo Slotine-Li.
Desde la carpeta del juego:
  ./py.sh src/aprendizaje/aprender.py e8                  # revisa que el movimiento actual se puede planificar; no mueve
  ./py.sh src/aprendizaje/aprender.py e8 --go -n 1        # un ensayo con el movimiento actual
  ./py.sh src/aprendizaje/aprender.py e8 --go -n 30       # aprender (se acumula: se puede cortar y seguir)
  ./py.sh src/aprendizaje/aprender.py e8 --resumen
Antes de --go: brazo en PARK, area despejada, mano en la fuente."""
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
sys.path.append(str(AQUI / "libs"))            # al final: numpy y scipy siguen siendo los del juego
import chess            # noqa: E402
import optuna           # noqa: E402
import plan_mover as M  # noqa: E402

ALTURAS = [80, 85, 90, 95, 101, 106, 112]      # mm de la punta al llegar sobre la casilla
ACTUAL = dict(v=M.V_VIAJE, rampa=M.RAMPA, giro_fin=0.75, estira_ini=0.3)
PIEZA = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
# se exige librar la posicion inicial aunque el tablero este vacio: asi lo aprendido sirve para jugar
TABLERO = {chess.square_name(s): PIEZA[p.piece_type] for s, p in chess.Board().piece_map().items()}
SEGUNDO = 0.05                                 # mm de vibracion que "cuesta" cada segundo de movimiento
BAJO = 43.0


def altura_actual(casilla):
    return int(M.columna_cargada(casilla, BAJO, 112.0)[0])


def planificar(casilla, alto, v, rampa, giro_fin, estira_ini, tope_deg=95):
    alt, col = M.columna(casilla, BAJO, float(alto))
    a = M.entre(alt, col, alto, min(BAJO + 26.0, alto - 15.0), 0.9)
    ida = M.temporizar(M.desde_park(a[0], giro_fin, estira_ini), v, rampa)
    vuelta = M.temporizar(M.desde_park(a[0], giro_fin, estira_ini)[::-1], v, rampa)
    # los choques se revisan sobre el mismo camino recorrido despacio (muestras mas juntas)
    camino = M.temporizar(M.desde_park(a[0], giro_fin, estira_ini), M.V_REVISION, M.RAMPA_REVISION)
    for tramo in (camino, camino[::-1]):
        holgura, quien = M.viaje_libre(tramo, TABLERO, casilla)
        if holgura < M.HOLGURA_LADO:
            raise M.SinPlan(f"pasa a {holgura:.1f} mm de la pieza de {quien}")
    _, park = M.salida_park()
    q = np.vstack([M.C.q_de_raw(park)[None], ida, a, np.repeat(a[-1:], 100, 0), a[::-1], vuelta, np.repeat(vuelta[-1:], 40, 0)])
    rapidez = np.degrees(np.abs(np.diff(q, axis=0)).max()) * 100
    if rapidez > tope_deg:
        raise M.SinPlan(f"velocidad de junta {rapidez:.0f} deg/s")
    return dict(q=q, lim_vib=M.limite_vibracion(q), R_tablero=M.Tbt[:3, :3], play_raw=park, fin_raw=park, suelta=True,
                eventos=json.dumps([dict(tipo="preparar_pinza", casilla=casilla, k=5, raw=M.raw_pinza(22.0))]))


def ejecutar(plan, carpeta, falso):
    carpeta.mkdir(parents=True, exist_ok=True)
    np.savez(carpeta / "plan.npz", **plan)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(["/usr/bin/python3", str(AQUI / "ensayo.py"), str(carpeta / "plan.npz"), str(carpeta)] + ([falso] if falso else []),
                       capture_output=True, text=True, env=env)
    (carpeta / "salida.txt").write_text(p.stdout + p.stderr)
    linea = [l for l in p.stdout.splitlines() if l.startswith("RESULTADO ")]
    if p.returncode or not linea:
        raise SystemExit("ENSAYO FALLIDO, paro todo (el brazo puede quedar sostenido):\n" + (p.stdout + p.stderr)[-800:])
    return json.loads(linea[0][10:])


def coste(r):
    if r["estado"] != "completa":
        return 10.0 + (1.0 - r["recorrido"])        # cortado: peor que cualquier completo; mejor cuanto mas lejos llego
    return r["rms_mm"] + 0.5 * r["pico_mm"] + SEGUNDO * r["segundos"]


def resumen(estudio):
    hechos = [t for t in estudio.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not hechos:
        print("todavia no hay ensayos en el robot"); return
    print(f"{len(hechos)} ensayos | cortados por vibracion: {sum(t.value >= 10 for t in hechos)}")
    for etiqueta, t in (("primero (movimiento actual)", hechos[0]), ("mejor", estudio.best_trial)):
        r = t.user_attrs
        print(f"{etiqueta:28s} #{t.number}: {r['estado']} | temblor {r['rms_mm']:.2f} mm (pico {r['pico_mm']:.2f}) | {r['segundos']:.1f} s | {t.params}")


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("casilla")
    ap.add_argument("-n", type=int, default=30)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--falso", action="store_true")
    ap.add_argument("--falso-vibra", action="store_true")
    ap.add_argument("--resumen", action="store_true")
    ap.add_argument("--carpeta", default=str(AQUI / "datos"))
    a = ap.parse_args()
    falso = "--falso-vibra" if a.falso_vibra else "--falso" if a.falso else None
    datos = Path(a.carpeta); datos.mkdir(parents=True, exist_ok=True)
    nombre = a.casilla + ("_falso" if falso else "")
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    estudio = optuna.create_study(study_name=nombre, storage=f"sqlite:///{datos / (nombre + '.db')}", load_if_exists=True,
                                  sampler=optuna.samplers.TPESampler(multivariate=True, n_startup_trials=10))
    if a.resumen:
        resumen(estudio); return
    actual = dict(alto=altura_actual(a.casilla), **ACTUAL)
    if not (a.go or falso):
        p = planificar(a.casilla, **actual)
        print(f"movimiento actual sobre {a.casilla}: {len(p['q']) / 100:.1f} s, {actual}\nCOMPROBACION (sin mover). Anade --go para ejecutar.")
        return
    if not estudio.trials:                         # primero el movimiento actual, tres veces: da la referencia y el ruido
        for _ in range(3):
            estudio.enqueue_trial(actual, skip_if_exists=False)

    def objetivo(t):
        x = dict(alto=t.suggest_categorical("alto", ALTURAS), v=t.suggest_float("v", 0.65, 1.6), rampa=t.suggest_float("rampa", 0.5, 1.5),
                 giro_fin=t.suggest_float("giro_fin", 0.55, 1.0), estira_ini=t.suggest_float("estira_ini", 0.0, 0.5))
        try:
            plan = planificar(a.casilla, **x)
        except M.SinPlan as e:                     # no se mueve: el optimizador aprende que por ahi no
            t.set_user_attr("sin_plan", str(e))
            raise optuna.TrialPruned()
        r = ejecutar(plan, datos / f"{nombre}_{time.strftime('%Y%m%d_%H%M%S')}_{t.number:03d}", falso)
        for k, v in r.items():
            t.set_user_attr(k, v)
        c = coste(r)
        print(f"ensayo {t.number:3d}: {r['estado']:32s} temblor {r['rms_mm']:.2f} mm (pico {r['pico_mm']:.2f}) | {r['segundos']:.1f} s | "
              f"{r['temp_C']:.0f} C | coste {c:.2f} | alto {x['alto']} v {x['v']:.2f} rampa {x['rampa']:.2f} giro {x['giro_fin']:.2f} estira {x['estira_ini']:.2f}", flush=True)
        if not r["en_park"]:
            t.study.stop(); print("El brazo no volvio a PARK: paro aqui.")
        elif r["temp_C"] >= 48 and not falso:
            print("48 C: 3 minutos de descanso", flush=True); time.sleep(180)
        return c

    movidos = 0

    def contar(estudio_, t):
        nonlocal movidos
        movidos += t.state == optuna.trial.TrialState.COMPLETE
        if movidos >= a.n:
            estudio_.stop()

    estudio.optimize(objetivo, n_trials=a.n * 4, callbacks=[contar])      # los sin plan no cuentan
    resumen(estudio)


if __name__ == "__main__":
    main()
