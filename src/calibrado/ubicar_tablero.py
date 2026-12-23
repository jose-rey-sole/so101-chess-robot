#!/usr/bin/env python3
"""Ubica el tablero en la base del robot con las fotos de muneca y la cinematica calibrada. NO toca el robot.
  <venv del juego>/python ubicar_tablero.py [carpeta]      -> tablero.json"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import calibrar as Z
import comun as C
import modelo_cal as M

cal = M.Cal()
ini = json.loads((C.AQUI / "tablero_fija.json").read_text())
T0, (SX, SY) = np.array(ini["T_base_tablero"]), ini["casilla"]
ESQ = np.array([[(i - 3) * SX, (j - 3) * SY, 0] for j in range(7) for i in range(7)], float)


def proyectar(P, Tbg, Tbt):
    return C.proyectar(np.asarray(P, float), Tbg, cal.Tgc, Tbt)


def canal(img):
    """Proporcion de rojo R/(R+G): separa naranja de verde sin que le afecten las sombras."""
    b = img.astype(np.float32)
    return cv2.GaussianBlur(np.clip(255 * b[:, :, 2] / (b[:, :, 2] + b[:, :, 1] + 1), 0, 255).astype(np.uint8), (5, 5), 0)


def desplazamiento(rojo, Tbg):
    """Corrige el error de prediccion de UNA foto: rectifica al plano del tablero y casa el damero ideal."""
    xs, ys = np.arange(-4 * SX, 4 * SX, 1.0), np.arange(-4 * SY, 4 * SY, 1.0)
    X, Y = np.meshgrid(xs, ys)
    px, z = proyectar(np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)], Tbg, T0)
    u, v = px[:, 0].reshape(X.shape).astype(np.float32), px[:, 1].reshape(X.shape).astype(np.float32)
    ok = (z.reshape(X.shape) > 60) & (u > 2) & (u < C.ANCHO - 3) & (v > 2) & (v < C.ALTO - 3)
    ok &= ~((v < 360) & ok & (cv2.remap(C.MASCARA, u, v, cv2.INTER_NEAREST) > 0))
    img = cv2.remap(rojo, u, v, cv2.INTER_LINEAR).astype(float)
    img = np.where(ok, img - img[ok].mean(), 0.0)
    mejor = (0.0, 0.0, 0.0)
    for dy in np.arange(-0.45 * SY, 0.45 * SY + 0.1, 1.0):
        fy = (-1.0) ** np.floor((ys - dy + 4 * SY) / SY)
        for dx in np.arange(-0.45 * SX, 0.45 * SX + 0.1, 1.0):
            fx = (-1.0) ** np.floor((xs - dx + 4 * SX) / SX)
            s = abs(fy @ img @ fx)
            if s > mejor[0]:
                mejor = (s, dx, dy)
    return mejor[1], mejor[2]


def es_cruce(rojo, P, Tbg):
    """Las cuatro casillas alrededor deben alternar (descarta dedos, sombras y bordes)."""
    q = np.array([P + [a * SX / 4, b * SY / 4, 0] for a, b in ((1, 1), (-1, -1), (1, -1), (-1, 1))])
    px, z = proyectar(q, Tbg, T0)
    if not ((px[:, 0] > 3) & (px[:, 0] < C.ANCHO - 4) & (px[:, 1] > 3) & (px[:, 1] < C.ALTO - 4)).all():
        return False
    v = [float(rojo[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].mean()) for x, y in px]
    salto = (v[0] + v[1]) / 2 - (v[2] + v[3]) / 2
    return abs(salto) > 30 and abs(v[0] - v[1]) < 0.5 * abs(salto) and abs(v[2] - v[3]) < 0.5 * abs(salto)


def detectar(img, Tbg):
    rojo = canal(img)
    dx, dy = desplazamiento(rojo, Tbg)
    P = ESQ + [dx, dy, 0]
    px, z = proyectar(P, Tbg, T0)
    idx = [k for k in range(49) if z[k] > 60 and 20 < px[k, 0] < C.ANCHO - 20 and 20 < px[k, 1] < C.ALTO - 20 and es_cruce(rojo, P[k], Tbg)]
    if not idx:
        return [], np.empty((0, 2)), (dx, dy)
    s = px[idx].astype(np.float32).reshape(-1, 1, 2)
    fino = cv2.cornerSubPix(rojo, s.copy(), (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.01))
    fino = cv2.cornerSubPix(rojo, fino, (6, 6), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.01))[:, 0]
    bueno = np.linalg.norm(fino - s[:, 0], axis=1) < 14
    return [k for k, b in zip(idx, bueno) if b], fino[bueno], (dx, dy)


def pose(x):
    return C.T(Z.rodr(x[:3]) @ T0[:3, :3], T0[:3, 3] + x[3:6])


def residuo(x, obs, escala):
    Tbt = pose(x)
    f = np.array([1 + x[6] / 100, 1 + x[7] / 100, 1.0]) if escala else np.ones(3)
    return np.concatenate([(proyectar(ESQ[o["idx"]] * f, o["Tbg"], Tbt)[0] - o["px"]).ravel() for o in obs])


def ajustar(obs, escala=False):
    x = np.zeros(8 if escala else 6)
    lam = 1e-3
    pasos = np.r_[np.full(3, 1e-4), np.full(3, 0.05), np.full(2, 0.05)][:len(x)]
    costo = lambda r: np.sum(np.where(np.abs(r) < 3, r ** 2, 6 * np.abs(r) - 9))
    for _ in range(50):
        r = residuo(x, obs, escala)
        w = np.sqrt(np.minimum(1.0, 3.0 / np.maximum(np.abs(r), 1e-9)))
        J = np.array([(residuo(x + d, obs, escala) - r) / d.sum() for d in np.diag(pasos)]).T * w[:, None]
        xn = x - np.linalg.solve(J.T @ J + lam * np.eye(len(x)), J.T @ (w * r))
        if costo(residuo(xn, obs, escala)) < costo(r):
            x, lam = xn, lam / 3
        else:
            lam *= 10
        if lam > 1e8:
            break
    return x


def error_mm(x, o):
    """Distancia sobre el tablero entre cada esquina real y donde la situa el modelo."""
    px, z = proyectar(ESQ[o["idx"]], o["Tbg"], pose(x))
    return np.linalg.norm(px - o["px"], axis=1) * z / C.K[0, 0]


def main():
    ses = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(C.AQUI.glob("tablero_2*"))[-1]
    obs, desp = [], []
    for c in json.loads((ses / "capturas.json").read_text()):
        img = cv2.imread(str(ses / f"pose_{c['k']:02d}.jpg"))
        Tbg = cal.gripper(C.q_de_raw(c["q_raw"]))
        idx, px, d = detectar(img, Tbg)
        desp.append(d)
        if len(idx) >= 4:
            obs.append(dict(k=c["k"], idx=idx, px=px, Tbg=Tbg))
    x = ajustar(obs)
    for o in obs:                                                     # quitar atipicos una vez
        e = error_mm(x, o); b = e < 4.0
        o["idx"] = [i for i, v in zip(o["idx"], b) if v]; o["px"] = o["px"][b]
    obs = [o for o in obs if len(o["idx"]) >= 4]
    x = ajustar(obs)
    Tbt = pose(x)
    n = sum(len(o["idx"]) for o in obs)
    cubiertas = len({i for o in obs for i in o["idx"]})
    todo = np.concatenate([error_mm(x, o) for o in obs])
    print(f"{len(obs)} fotos, {n} esquinas ({cubiertas} de 49 distintas) | desplazamiento previo por foto: mediana {np.median(np.abs(desp), axis=0).round(1).tolist()} mm")
    print(f"ajuste del tablero: error {todo.mean():.2f} mm de media, p95 {np.percentile(todo, 95):.2f} mm")
    fuera = []
    for g in range(4):
        xg = ajustar([o for i, o in enumerate(obs) if i % 4 != g])
        fuera += [e for i, o in enumerate(obs) if i % 4 == g for e in error_mm(xg, o)]
    print(f"en fotos NO usadas: {np.mean(fuera):.2f} mm de media, p95 {np.percentile(fuera, 95):.2f} mm")
    c = Tbt[:3, 3]; yaw = np.degrees(np.arctan2(Tbt[1, 0], Tbt[0, 0]))
    incl = np.degrees(np.arccos(Tbt[2, 2]))
    esquina = (Tbt @ [-4 * SX, -4 * SY, 0, 1])[:3]
    print(f"TABLERO: centro ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}) mm | girado {yaw:+.2f} deg | inclinado {incl:.2f} deg")
    print(f"  esquina cercana izquierda ({esquina[0]:.1f}, {esquina[1]:.1f}, {esquina[2]:.1f}) | el juego supone (-132, 113, 5.3)")
    dif = np.array([(Tbt @ np.r_[p, 1])[:3] - (T0 @ np.r_[p, 1])[:3] for p in ESQ])
    print(f"  frente a la camara fija: {np.linalg.norm(dif[:, :2], axis=1).mean():.1f} mm en el plano (media), altura {dif[:, 2].mean():+.1f} mm")
    xs = ajustar(obs, escala=True)
    print(f"  casilla medida dejandola libre: {SX * (1 + xs[6] / 100):.2f} x {SY * (1 + xs[7] / 100):.2f} mm (nominal {SX:.0f} x {SY:.0f})")
    (C.AQUI / "tablero.json").write_text(json.dumps(dict(T_base_tablero=Tbt.tolist(), casilla=[SX, SY], fotos=len(obs), esquinas=n,
                                                       error_mm=float(todo.mean()), fuera_mm=float(np.mean(fuera)), sesion=ses.name), indent=1))
    # imagen de control
    o = max(obs, key=lambda o: len(o["idx"]))
    img = cv2.imread(str(ses / f"pose_{o['k']:02d}.jpg"))
    px, _ = proyectar(ESQ, o["Tbg"], Tbt)
    for p in px:
        if 0 < p[0] < C.ANCHO and 0 < p[1] < C.ALTO:
            cv2.drawMarker(img, tuple(p.astype(int)), (255, 0, 0), cv2.MARKER_CROSS, 14, 2)
    for p in o["px"]:
        cv2.circle(img, tuple(p.astype(int)), 9, (255, 255, 255), 2)
    cv2.imwrite(str(ses / "control.jpg"), img)


if __name__ == "__main__":
    main()
