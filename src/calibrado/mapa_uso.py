"""Error esperado (real - modelo, mm, marco del tablero) en (x, y) segun el mapa de la espiral. Solo numpy."""
import json
from pathlib import Path

import numpy as np

_F = Path(__file__).resolve().parent / "mapa.json"
_C = np.array(json.loads(_F.read_text())["coef"]) if _F.exists() else np.zeros((6, 3))


def error_mapa(x, y):
    x, y = x / 100, y / 100
    return np.array([1, x, y, x * x, x * y, y * y]) @ _C
