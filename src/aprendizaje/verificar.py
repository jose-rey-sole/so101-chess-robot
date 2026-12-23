#!/usr/bin/env python3
"""Verificacion antes de jugar: cinco jugadas reales (con la pinza vacia) por el mismo ejecutor del juego, a la velocidad
actual, con la regla aprendida y la captura sin pasar por PLAY. Se detiene al primer problema.
  env -u PYTHONPATH /usr/bin/python3 src/aprendizaje/verificar.py       MUEVE EL ROBOT: tablero SIN piezas, brazo en PARK"""
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
CALIB = Path(__file__).resolve().parents[1] / "calibrado"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dinamica"))
import curso_run as R                 # noqa: E402
from control_run import a_rad         # noqa: E402

env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
env.update(OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
for archivo in sorted(glob.glob(str(AQUI / "verif/*.npz"))):
    nombre = Path(archivo).stem
    antes = set(glob.glob(str(CALIB / "partidas/*")))
    p = subprocess.run(["/usr/bin/python3", str(CALIB / "mover_run.py"), archivo], capture_output=True, text=True, env=env)
    nuevas = sorted(set(glob.glob(str(CALIB / "partidas/*"))) - antes)
    estado = [l for l in p.stdout.splitlines() if l.startswith(("ronda", "!!!"))]
    texto = f"{nombre:14s} {estado[-1] if estado else (p.stdout + p.stderr)[-200:]}"
    logs = glob.glob(nuevas[-1] + "/curso_fino_*.npz") if nuevas else []
    if logs:
        d, x = np.load(archivo), np.load(logs[0])
        q = np.array([a_rad(a) for a in x["lectura"][:, :, 0]])
        e = q - d["q"][x["k"]]
        freno = max(R.vaiven(e[i - 60:i]) for i in range(60, len(e) + 1))
        texto += (f"\n               atraso max {int(np.abs(x['orden'] - x['lectura'][:, :, 0]).max())} de 280 | error max {np.degrees(np.abs(e).max()):.1f} de 10 deg"
                  f" | freno {np.degrees(freno):.2f} deg")
    print(texto, flush=True)
    if p.returncode not in (0, 3):              # 3 = pinza vacia, que aqui es lo esperado
        raise SystemExit("PARO AQUI. El brazo queda sostenido: aparcalo con ./py.sh control/ruta.py park --go (area despejada).")
print("Las cinco completas.")
