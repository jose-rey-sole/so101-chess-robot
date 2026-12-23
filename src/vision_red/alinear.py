"""Sigue a la camara fija si se mueve, mirando SOLO el tablero (lo de alrededor esta a otras alturas y engana).
  1. desplazamiento grueso (hasta +-100 px): donde encajan mejor los colores claro / oscuro de las 64 casillas;
  2. ajuste fino: se busca cada cruce interior visible y se calcula la homografia con ellos."""
import json
from pathlib import Path

import cv2
import numpy as np

CAL = Path(__file__).resolve().parents[1] / "calibrado"
QUADS = json.loads((CAL / "cuadros_fija.json").read_text())

# homografia casilla (columna, fila en la imagen) -> pixel de la foto de referencia
_centros = np.float32([np.mean(q, axis=0) for q in QUADS.values()])
_cols = np.float32([["abcdefgh".index(n[0]), int(n[1]) - 1] for n in QUADS])          # (letra, numero)
_H0 = cv2.findHomography(_cols + 0.5, _centros)[0]
px = lambda uv, H=_H0: cv2.perspectiveTransform(np.float32(uv).reshape(1, -1, 2), H)[0]
# puntos junto a las esquinas de cada casilla (el centro lo tapa la pieza) y color esperado
_d = (0.14, 0.86)
_muestras = np.float32([[c + a, f + b] for c in range(8) for f in range(8) for a in _d for b in _d])
_signo = np.float32([1 if (c + f) % 2 else -1 for c in range(8) for f in range(8) for a in _d for b in _d])
_cruces = np.float32([[c, f] for c in range(1, 8) for f in range(1, 8)])


def croma(img):
    """R / (R + G): distingue las dos clases de casilla sin que importen las sombras."""
    b, g, r = cv2.split(img.astype(np.float32))
    return cv2.GaussianBlur(r / (r + g + 1.0), (0, 0), 1.5)


def _en(c, pts):
    x = np.clip(pts[:, 0].round().astype(int), 0, c.shape[1] - 1)
    y = np.clip(pts[:, 1].round().astype(int), 0, c.shape[0] - 1)
    return c[y, x]


_ref = cv2.imread(str(CAL / "fija_tablero.jpg"))
_signo *= float(np.sign(np.mean((_en(croma(_ref), px(_muestras)) - np.median(_en(croma(_ref), px(_muestras)))) * _signo)))


def acuerdo(c, H):
    """fraccion de puntos de muestra cuyo color es el que toca segun H."""
    v = _en(c, px(_muestras, H))
    return float(np.mean(np.sign(v - (np.percentile(v, 20) + np.percentile(v, 80)) / 2) == _signo))


def _desplazamiento(c):
    base = px(_muestras)
    mejor = (-1e9, 0, 0)
    for paso, radio in ((8, 100), (2, 8)):
        _, cx, cy = mejor if paso == 2 else (0, 0, 0)
        for dx in range(cx - radio, cx + radio + 1, paso):
            for dy in range(cy - radio, cy + radio + 1, paso):
                v = _en(c, base + np.float32([dx, dy]))
                nota = float(np.mean(np.clip(v - np.median(v), -0.15, 0.15) * _signo))
                if nota > mejor[0]:
                    mejor = (nota, dx, dy)
    return mejor[1], mejor[2]


def _plantilla(lado):
    u = np.arange(-lado, lado + 1, dtype=np.float32)
    x, y = np.meshgrid(u, u)
    return (np.tanh(x / 1.5) * np.tanh(y / 1.5)).astype(np.float32)


def _afinar(c, H, radio):
    lado = 14
    t = _plantilla(lado)
    pred = px(_cruces, H)
    # inclinacion de la cuadricula en cada cruce, para girar la plantilla
    de, a = [], []
    for uv, p in zip(_cruces, pred):
        e = px([uv + [0.2, 0]], H)[0] - p
        ang = np.degrees(np.arctan2(e[1], e[0]))
        ang = (ang + 45) % 90 - 45
        tr = cv2.warpAffine(t, cv2.getRotationMatrix2D((lado, lado), -ang, 1.0), t.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        x0, y0 = int(round(p[0])) - lado - radio, int(round(p[1])) - lado - radio
        if x0 < 0 or y0 < 0 or x0 + 2 * (lado + radio) + 1 > c.shape[1] or y0 + 2 * (lado + radio) + 1 > c.shape[0]:
            continue
        zona = c[y0:y0 + 2 * (lado + radio) + 1, x0:x0 + 2 * (lado + radio) + 1]
        r = np.abs(cv2.matchTemplate(zona, tr, cv2.TM_CCOEFF_NORMED))
        _, val, _, (ix, iy) = cv2.minMaxLoc(r)
        if val < 0.6 or not (0 < ix < r.shape[1] - 1 and 0 < iy < r.shape[0] - 1):
            continue
        sub = lambda m, z, p_: 0.5 * (m - p_) / (m - 2 * z + p_) if m - 2 * z + p_ else 0.0
        de.append(uv)
        a.append([x0 + lado + ix + sub(r[iy, ix - 1], r[iy, ix], r[iy, ix + 1]), y0 + lado + iy + sub(r[iy - 1, ix], r[iy, ix], r[iy + 1, ix])])
    if len(de) < 12:
        return None, 0
    H2, ok = cv2.findHomography(np.float32(de), np.float32(a), cv2.RANSAC, 2.5)
    return H2, 0 if H2 is None else int(ok.sum())


def homografia(img):
    """-> H (foto de referencia -> foto actual) o None si no se puede asegurar."""
    c = croma(img)
    dx, dy = _desplazamiento(c)
    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]) @ _H0
    n = 0
    for radio in (30, 14, 8):
        H2, n2 = _afinar(c, H, radio)
        if H2 is None or n2 < 12:
            break
        H, n = H2, n2
    if n < 14 or acuerdo(c, H) < 0.8:
        return None
    return H @ np.linalg.inv(_H0)


def cuadros(H):
    return {n: cv2.perspectiveTransform(np.float32(q)[None], H)[0].tolist() for n, q in QUADS.items()}
