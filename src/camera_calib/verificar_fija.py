#!/usr/bin/env python3
"""VERIFICACION con la camara FIJA (brazo apartado): posicion de una pieza blanca respecto al centro de su casilla, en mm del MUNDO. Usa las 49 esquinas interiores del tablero
(detector clasico + subpixel), la homografia ideal->imagen para las 64 casillas, la homografia metrica H_tablero (escala real, medida con el ChArUco impreso) y la pieza como
mancha blanca (centroide). Convencion (modo negras, camara fija): derecha de la imagen = -X del mundo, abajo = +Y; archivo a a la izquierda, fila 8 arriba.
  ./py.sh camera_calib/verificar_fija.py [casilla] [--image f.png]"""
import sys, json, argparse
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
from localize_platform import load_intrinsics

def board_lattice(gray):
    x0, y0, x1, y1 = 520, 120, 1420, 1050; roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), 2)
    ok, c7 = cv2.findChessboardCorners(roi, (7, 7), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok: return None
    c7 = (c7 + np.array([x0, y0], np.float32)).astype(np.float32); c7 = cv2.cornerSubPix(gray, c7, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.005)); P = c7.reshape(7, 7, 2)
    if P[0, 0, 1] > P[6, 0, 1]: P = P[::-1]                                           # fila 0 = arriba
    if P[0, 0, 0] > P[0, 6, 0]: P = P[:, ::-1]                                        # columna 0 = izquierda
    return P

def centers(P):
    gx, gy = np.meshgrid(np.arange(7), np.arange(7)); Hh, _ = cv2.findHomography(np.c_[gx.ravel(), gy.ravel()].astype(np.float32), P.reshape(-1, 2), 0)
    def px(s_, t_): q = Hh @ np.array([s_, t_, 1.0]); return q[:2] / q[2]
    C = {}
    for f in range(8):                                                                # f: columna 0..7 -> archivo a..h (izquierda->derecha); r: fila 0..7 -> rango 8..1 (arriba->abajo)
        for r in range(8): C[("abcdefgh"[f], 8 - r)] = px(f - 0.5, r - 0.5)           # centro de la casilla = entre las esquinas (f-1, r-1) y (f, r) en coordenadas de esquina interior
    return C, Hh

def pawn_blob(img, near_px, rad=120):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); hue = (hsv[..., 0] > 80) & (hsv[..., 0] < 106); m = ((hue & (hsv[..., 2] > 165) & (hsv[..., 1] > 90)) | (hue & (hsv[..., 2] > 225) & (hsv[..., 1] > 25))).astype(np.uint8) * 255      # pieza cian normal O sobreexpuesta (zonas muy iluminadas: V>225, S baja)      # la camara fija ve la pieza cian (H~91, S~150, V>200); la madera es naranja
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); zone = np.zeros_like(m); cv2.circle(zone, (int(near_px[0]), int(near_px[1])), rad, 255, -1); m = cv2.bitwise_and(m, zone)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cnts = [c for c in cnts if cv2.contourArea(c) > 500]
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea); M = cv2.moments(c); return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]), c

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("square", nargs="?", default="g6"); ap.add_argument("--image", default=None); ap.add_argument("--recalibrar", action="store_true", help="redetecta y guarda la reticula (tablero libre y camara sin mover)"); a = ap.parse_args()
    img = cv2.imread(a.image); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); K, D, _, _ = load_intrinsics("global"); lat = ROOT / "reports/phase5_handeye/lattice_fija_px.npy"
    if a.recalibrar: P = board_lattice(gray); np.save(lat, P) if P is not None else None
    else: P = np.load(lat) if lat.exists() else board_lattice(gray)
    if P is None: raise SystemExit("no encuentro las 49 esquinas: usa --recalibrar con el tablero LIBRE (sin piezas) y el brazo apartado")
    C, Hh = centers(P); sq = (a.square[0], int(a.square[1])); ctr = C[sq]; r = pawn_blob(img, ctr)
    if r is None: raise SystemExit(f"no veo una pieza blanca cerca de {a.square}")
    pc, cnt = r; Hm = np.load(ROOT / "reports/phase5_handeye/H_tablero.npy")
    def mm(p): u = cv2.undistortPoints(np.array(p, np.float32).reshape(1, 1, 2), K, D, P=K); return cv2.perspectiveTransform(u, Hm).reshape(2)
    d = mm(pc) - mm(ctr)                                                              # mm en el marco metrico del plano (ejes de la imagen: derecha, abajo)
    err_world = np.array([-d[0], d[1]])                                               # derecha = -X, abajo = +Y (modo negras)
    print(f"{a.square}: centro de la casilla en px {np.round(ctr)}, pieza (centroide) en {np.round(pc)} | desplazamiento de la pieza respecto al centro: mundo dx={err_world[0]:+.1f} mm, dy={err_world[1]:+.1f} mm (|{np.linalg.norm(err_world):.1f}| mm)")
    vis = img.copy(); cv2.drawContours(vis, [cnt], -1, (0, 255, 0), 2); cv2.circle(vis, (int(ctr[0]), int(ctr[1])), 10, (0, 0, 255), 3); cv2.circle(vis, (int(pc[0]), int(pc[1])), 6, (0, 255, 255), -1); cv2.imwrite(str(ROOT / "reports/phase5_handeye/verificar_fija.jpg"), vis)

if __name__ == "__main__": main()
