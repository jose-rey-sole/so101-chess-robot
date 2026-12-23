"""Regla aprendida en el robot (aprendizaje iterativo, 8-dic): cuanto corregir la referencia de un viaje SIN pieza segun la
velocidad, la aceleracion y el sentido del plan. Slotine-Li sigue la referencia corregida. Pesos en regla_ilc.json
(salen de src/aprendizaje/generalizar.py). Probada en el brazo a 74 deg/s: se aparta del camino un 40-50 % menos."""
import json
from pathlib import Path

import numpy as np

DATOS = json.loads((Path(__file__).resolve().parent / "regla_ilc.json").read_text())
TOPE = np.radians([2.0, 4.0, 4.0, 4.0, 4.0])          # la base es la que mas atraso trae: se le deja corregir menos


def _mover(x, n):
    y = np.roll(x, -n)
    if n > 0:
        y[-n:] = 0
    elif n < 0:
        y[:-n] = 0
    return y


def _rasgos(q, j):
    v = np.gradient(q[:, j], 0.01)
    a = np.gradient(v, 0.01)
    s = np.zeros(len(q))
    for k in range(1, len(q)):
        s[k] = np.clip(s[k - 1] + (q[k, j] - q[k - 1, j]) / np.radians(0.25), -1, 1)
    return np.array([_mover(v, n) for n in DATOS["lejos"]] + [a / 10, _mover(a, 10) / 10, s * np.radians(1)]).T


def _pasabajo(x, corte=3.5):
    y = np.vstack([np.repeat(x[:1], 200, 0), x, np.repeat(x[-1:], 200, 0)])
    f = np.fft.rfftfreq(len(y), 0.01)
    return np.fft.irfft(np.fft.rfft(y, axis=0) / (1 + (f / corte) ** 8)[:, None], len(y), axis=0)[200:200 + len(x)]


def correccion(q, tramos):
    """q: plan completo (muestras de 10 ms, 5 juntas). tramos: [(inicio, fin)] en los que la pinza va vacia y de viaje.
    -> correccion (rad) del mismo tamano que q, cero fuera de esos tramos y con entrada y salida suaves."""
    mueve = np.convolve((np.abs(np.gradient(q, 0.01, axis=0)).max(1) > np.radians(2)).astype(float), np.ones(30) / 30, mode="same")
    c = np.array([_rasgos(q, j) @ np.array(DATOS["W"][j]) for j in range(5)]).T
    c = np.clip(_pasabajo(c) * np.clip(mueve, 0, 1)[:, None], -TOPE, TOPE)
    dentro = np.zeros(len(q))
    for a, b in tramos:
        n = b - a
        borde = np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / 30, 0, 1)
        dentro[a:b] = borde * borde * (3 - 2 * borde)
    return c * dentro[:, None]
