#!/usr/bin/env python3
"""Pose de la hoja vista por la camara de muneca. Parte de una pose aproximada (anclas leidas a mano o prediccion) y localiza TODAS las dianas.
  <venv del juego>/python -I src/calibrado/ver_hoja.py foto.jpg hoja_254ppp.png anclas.json [vista.jpg]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
PROY = Path(__file__).resolve().parents[1]
HOJA = json.loads((AQUI / "hoja.json").read_text())
PUNTOS = {n: np.array([x, y, 0.0]) for n, (x, y) in HOJA["puntos_mm"].items()}
fs = cv2.FileStorage(str(PROY.parent / "calibration/intrinsics_wrist.yaml"), cv2.FILE_STORAGE_READ)
K, D = fs.getNode("K").mat(), fs.getNode("D").mat()
TPL = None


def pnp(obj, img_px, previo=None):
    if previo is None:
        _, rv, tv, _ = cv2.solvePnPGeneric(obj, img_px, K, D, flags=cv2.SOLVEPNP_IPPE)
        rv, tv = rv[0], tv[0]
    else:
        rv, tv = previo
    _, rv, tv = cv2.solvePnP(obj, img_px, K, D, rv.copy(), tv.copy(), True, cv2.SOLVEPNP_ITERATIVE)
    return rv, tv


def plano(x):
    x = x.astype(np.float32)
    return x - cv2.GaussianBlur(x, (0, 0), 9)


def localizar(gris, rv, tv, plantilla, busca=14, proyectar=None):
    """Busca cada diana alrededor de donde la predice la pose. -> {nombre: pixel}"""
    h, w = plantilla.shape
    if proyectar is None:
        proyectar = lambda X: cv2.projectPoints(X, rv, tv, K, D)[0][:, 0]
    A = np.array([[0.1, 0, -w / 20], [0, -0.1, h / 20], [0, 0, 1]])                  # pixel de plantilla -> mm de hoja
    G = plano(gris)
    out = {}
    for n, P in PUNTOS.items():
        mm_ = np.array([[P[0] + dx, P[1] + dy, 0] for dx in (-7, 7) for dy in (-7, 7)], float)
        px = proyectar(mm_)
        c = proyectar(P[None])[0]
        r = int(np.ptp(px, axis=0).max() / 2)
        u, v = int(round(c[0])), int(round(c[1]))
        if not (r + busca <= u < gris.shape[1] - r - busca and r + busca <= v < gris.shape[0] - r - busca) or r < 8:
            continue
        H, _ = cv2.findHomography(mm_[:, :2], px)
        esperado = cv2.warpPerspective(plantilla, H @ A, (gris.shape[1], gris.shape[0]), borderValue=255)
        T = plano(esperado[v - r:v + r + 1, u - r:u + r + 1])
        m = cv2.matchTemplate(G[v - r - busca:v + r + busca + 1, u - r - busca:u + r + busca + 1], T, cv2.TM_CCOEFF_NORMED)
        _, val, _, (i, j) = cv2.minMaxLoc(m)
        if val < 0.4 or not (0 < i < 2 * busca and 0 < j < 2 * busca):
            continue
        sub = lambda a, b, c_: 0.5 * (a - c_) / (a - 2 * b + c_ + 1e-9)
        d = np.array([i + sub(m[j, i - 1], m[j, i], m[j, i + 1]) - busca, j + sub(m[j - 1, i], m[j, i], m[j + 1, i]) - busca])
        out[n] = c + d
    return out


def por_homografia(H):
    """Proyeccion hoja -> imagen con una homografia en el plano sin distorsion: no depende de la pose ni de la focal."""
    def f(X):
        u = cv2.perspectiveTransform(X[None, :, :2].astype(float), H)[0]
        n = cv2.perspectiveTransform(u[None], np.linalg.inv(K))[0]
        return cv2.projectPoints(np.c_[n, np.ones(len(n))], np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    return f


def detectar(gris, obj0, px0, plantilla, vueltas=5, semillas_fiables=True):
    """Desde unas pocas correspondencias seguras (marcas), crece por homografia hasta localizar todas las dianas visibles.
    -> (objetos mm, pixeles, residuo de la homografia en px)"""
    sin_d = lambda p: cv2.undistortPoints(p[:, None].astype(float), K, D, P=K)[:, 0]
    obj, px = obj0.copy(), px0.copy()
    for k in range(vueltas):
        H, _ = cv2.findHomography(obj[:, :2], sin_d(px))
        if H is None:
            return obj0, px0, np.zeros(len(px0))
        vistos = localizar(gris, None, None, plantilla, busca=34 if k == 0 else 20 if k == 1 else 12, proyectar=por_homografia(H))
        if len(vistos) < (3 if semillas_fiables else 4):
            break
        o2 = np.array([PUNTOS[n] for n in vistos]); p2 = np.array([vistos[n] for n in vistos])
        if semillas_fiables:                               # marcas: valen como puntos. Predicciones: solo para empezar a buscar
            o2 = np.vstack([obj0, o2]); p2 = np.vstack([px0, p2])
        if len(o2) < 4:
            break
        H2, inl = cv2.findHomography(o2[:, :2], sin_d(p2), cv2.RANSAC, 3.0 if k < 2 else 2.0)
        if H2 is None:
            break
        obj, px = o2[inl.ravel() > 0], p2[inl.ravel() > 0]
    if not semillas_fiables and obj is not None and np.array_equal(obj, obj0):
        return np.empty((0, 3)), np.empty((0, 2)), np.empty(0)
    H, _ = cv2.findHomography(obj[:, :2], sin_d(px))
    res = np.linalg.norm(cv2.perspectiveTransform(obj[None, :, :2].astype(float), H)[0] - sin_d(px), axis=1)
    return obj, px, res


def resolver(gris, rv, tv, plantilla, vueltas=3):
    for _ in range(vueltas):
        vistos = localizar(gris, rv, tv, plantilla)
        obj = np.array([PUNTOS[n] for n in vistos]); px = np.array([vistos[n] for n in vistos])
        rv, tv = pnp(obj, px, (rv, tv))
        err = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, D)[0][:, 0] - px, axis=1)
        buenos = err < max(2.5, 3 * np.median(err))
        rv, tv = pnp(obj[buenos], px[buenos], (rv, tv))
        err = np.linalg.norm(cv2.projectPoints(obj[buenos], rv, tv, K, D)[0][:, 0] - px[buenos], axis=1)
    return rv, tv, {n: vistos[n] for n, b in zip(vistos, buenos) if b}, err


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1]); gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plantilla = cv2.imread(sys.argv[2], 0)
    anclas = json.loads(Path(sys.argv[3]).read_text())
    rv, tv = pnp(np.array([PUNTOS[n] for n in anclas]), np.array(list(anclas.values()), float))
    rv, tv, vistos, err = resolver(gris, rv, tv, plantilla)
    dist = float(np.linalg.norm(tv))
    print(f"dianas localizadas: {len(vistos)} | error de reproyeccion: medio {err.mean():.2f} px, max {err.max():.2f} px (= {err.mean() * dist / K[0, 0]:.2f} mm a {dist:.0f} mm)")
    (AQUI / "ultima_pose.json").write_text(json.dumps(dict(rvec=rv.ravel().tolist(), tvec=tv.ravel().tolist(), vistos={n: v.tolist() for n, v in vistos.items()})))
    if len(sys.argv) > 4:
        for n, P in PUNTOS.items():
            c = cv2.projectPoints(P[None], rv, tv, K, D)[0][0, 0]
            if 0 <= c[0] < img.shape[1] and 0 <= c[1] < img.shape[0]:
                cv2.circle(img, tuple(np.int32(np.round(c))), 4, (0, 255, 0) if n in vistos else (0, 0, 255), -1)
                cv2.putText(img, n, tuple(np.int32(c) + (6, -6)), 0, 0.5, (0, 160, 0), 1)
        cv2.imwrite(sys.argv[4], img)
