#!/usr/bin/env python3
"""Mide con la camara de muneca cuanto se equivoca la cinematica calibrada en la postura actual. NO toca el robot.
Proceso auxiliar (venv del juego): lee por stdin lineas JSON {"foto": ruta, "q_raw": [5]} y responde {"error_mm": [x,y,z] en el
marco del tablero (real - lo que cree el modelo), "n": cruces, "px": residuo}."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import calibrar as Z
import comun as C
import modelo_cal as M
from mapa_uso import error_mapa
import ubicar_tablero as U

cal = M.Cal()
Tbt = np.array(json.loads((C.AQUI / "tablero.json").read_text())["T_base_tablero"])
U.T0 = Tbt
TCP_C = (np.linalg.inv(cal.Tgc) @ np.r_[M.T_GT[:3, 3], 1])[:3]


H_PIEZA = 25.0                      # altura del punto del eje de la pieza que marca la red
_red = None


def red():
    """Proceso con torch que corre la red de la camara de muneca (se arranca una sola vez)."""
    global _red
    if _red is None:
        _red = subprocess.Popen([os.environ.get("SO101_TORCH_PYTHON", sys.executable), "-I", str(Path(__file__).resolve().parents[1] / "vision_red/ojo_red.py")],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        while True:
            linea = _red.stdout.readline()
            assert linea, "la red de la camara no arranco"
            if linea.strip() == "listo":
                break
    return _red


def buscar_pieza(img, rv, t, xy, mapa=None):
    """-> (desvio en mm de la pieza respecto a xy, confianza) con la pose de camara dada (tablero -> camara)."""
    pc = cv2.projectPoints(np.array([[xy[0], xy[1], H_PIEZA]], float), rv, t, C.K, C.D)[0][0, 0]
    x0, y0 = int(round(pc[0] - 192)), int(round(pc[1] - 192))
    recorte = cv2.warpAffine(img, np.float32([[1, 0, -x0], [0, 1, -y0]]), (384, 384), borderMode=cv2.BORDER_REPLICATE)
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as f:
        np.save(f, recorte)
    try:
        p = red()
        p.stdin.write(json.dumps(dict(npy=f.name, mapa=mapa)) + "\n"); p.stdin.flush()
        r = json.loads(p.stdout.readline())
    finally:
        os.unlink(f.name)
    # rayo del pixel -> plano a H_PIEZA del tablero
    n = cv2.undistortPoints(np.array([[[r["u"] + x0, r["v"] + y0]]], float), C.K, C.D)[0, 0]
    R = cv2.Rodrigues(rv)[0]
    ojo, dirigido = -R.T @ np.ravel(t), R.T @ np.array([n[0], n[1], 1.0])
    P = ojo + dirigido * (H_PIEZA - ojo[2]) / dirigido[2]
    return [float(P[0] - xy[0]), float(P[1] - xy[1])], float(r["conf"])


def medir(foto, q_raw, peon=None):
    """peon = (x, y) del centro de la casilla (mm, tablero): ademas devuelve donde esta el peon respecto a ese centro."""
    img = cv2.imread(str(foto))
    q = C.q_de_raw(q_raw)
    Tbg = cal.gripper(q)
    idx, px, _ = U.detectar(img, Tbg)
    claro = img.max(axis=2)                                        # descartar "cruces" sobre el peon o los dedos (negros)
    limpio = [i for i, p in enumerate(px) if np.mean(claro[max(0, int(p[1]) - 9):int(p[1]) + 10, max(0, int(p[0]) - 9):int(p[0]) + 10] > 70) > 0.85]
    idx, px = [idx[i] for i in limpio], px[limpio]
    T0 = np.linalg.inv(Tbg @ cal.Tgc) @ Tbt                        # pose del tablero en la camara segun el modelo

    def sin_cruces(px_resid):
        """Sin cruces suficientes: el peon se busca con la pose del modelo corregida por el mapa."""
        out = dict(error_mm=None, n=len(idx), px=px_resid)
        if peon is not None:
            R_, t_ = T0[:3, :3], T0[:3, 3] - T0[:3, :3] @ error_mapa(*peon)
            desvio, conf = buscar_pieza(img, cv2.Rodrigues(R_)[0], t_.reshape(3, 1), peon)
            out.update(peon_mm=desvio, solape=conf)
        return out

    if len(idx) < 4:                                               # 4 bastan: la pose va anclada a la del modelo
        return sin_cruces(None)
    obj = U.ESQ[idx].astype(float)

    def pose(x):
        return Z.rodr(x[:3]) @ T0[:3, :3], T0[:3, 3] + x[3:]

    def res(x):
        R, t = pose(x)
        pr = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t.reshape(3, 1), C.K, C.D)[0][:, 0]
        # el giro casi se deja como dice el modelo (0,3 deg): con cruces solo a un lado, un giro libre se amplifica en la punta
        return np.r_[(pr - px).ravel(), x[:3] / np.radians(0.3), x[3:] / 5.0]

    x = np.zeros(6)
    for _ in range(15):
        r = res(x)
        w = np.r_[np.sqrt(np.minimum(1.0, 2.0 / np.maximum(np.abs(r[:-6]), 1e-9))), np.ones(6)]
        J = np.array([(res(x + dx) - r) / dx.sum() for dx in np.diag([1e-4] * 3 + [0.02] * 3)]).T
        x = x - np.linalg.solve((J * w[:, None]).T @ (J * w[:, None]) + 1e-9 * np.eye(6), (J * w[:, None]).T @ (w * r))
    R, t = pose(x)
    real = (np.linalg.inv(C.T(R, t)) @ np.r_[TCP_C, 1])[:3]
    creido = (np.linalg.inv(Tbt) @ cal.tcp(q))[:3, 3]
    resid = float(np.linalg.norm(res(x)[:-6].reshape(-1, 2), axis=1).mean())
    if resid > 4.0:
        return sin_cruces(resid)
    out = dict(error_mm=(real - creido).tolist(), n=len(idx), px=resid)
    if peon is not None:
        # misma pose que al entrenar (datos_muneca.py): la del modelo, trasladada por el error medido en los cruces
        t_n = T0[:3, 3] - T0[:3, :3] @ (real - creido)
        desvio, conf = buscar_pieza(img, cv2.Rodrigues(T0[:3, :3])[0], t_n.reshape(3, 1), peon)
        out.update(peon_mm=desvio, solape=conf)
    return out


if __name__ == "__main__":
    red()                                                  # la red queda cargada antes de que el brazo se mueva
    print("listo", flush=True)
    for linea in sys.stdin:
        try:
            p = json.loads(linea)
            print(json.dumps(medir(p["foto"], p["q_raw"], p.get("peon"))), flush=True)
        except Exception as e:                              # nunca dejar al control esperando
            print(json.dumps(dict(error_mm=None, n=0, px=None, fallo=repr(e))), flush=True)
