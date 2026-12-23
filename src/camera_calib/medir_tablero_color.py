#!/usr/bin/env python3
"""Mide el tablero de papel de colores chillones con la camara fija: segmenta los dos colores, halla las 7x7 esquinas interiores y las lleva al MUNDO (mm, marco Fusion) con la pose de la camara
(reports/phase5_camera_pnp/localizacion.json, intrinsics_global.yaml). Da centro, giro, tamano de casilla y la posicion de cada esquina respecto a lo previsto (centro (0,225) mm, casilla 33 x 28).
  ./py.sh camera_calib/medir_tablero_color.py [--image f.jpg] [--z 0.3]"""
import sys, json, argparse, urllib.request
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
from localize_platform import load_intrinsics

def pixel_a_mundo(pts, z0, K, D, rvec, tvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1)); t = np.asarray(tvec, float).reshape(3); C = -R.T @ t; out = []
    for u, v in np.asarray(pts, float).reshape(-1, 2):
        d = cv2.undistortPoints(np.array([[[u, v]]], np.float32), K, D).reshape(2); dc = np.array([d[0], d[1], 1.0]); dw = R.T @ dc; s = (z0 - C[2]) / dw[2]; out.append(C + s * dw)
    return np.array(out)

def segmenta(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    azul = ((H > 100) & (H < 135) & (S > 110) & (V > 60)); lima = ((H > 25) & (H < 55) & (S > 110) & (V > 70))
    return azul, lima

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--image"); ap.add_argument("--z", type=float, default=0.3); ap.add_argument("--guardar", default=None); a = ap.parse_args()
    im = cv2.imread(a.image) if a.image else cv2.imdecode(np.frombuffer(urllib.request.urlopen("http://127.0.0.1:8766/fixed_raw.jpg", timeout=5).read(), np.uint8), cv2.IMREAD_COLOR)
    azul, lima = segmenta(im); both = (azul | lima).astype(np.uint8) * 255; both = cv2.morphologyEx(cv2.morphologyEx(both, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))      # el paso azul<->lima pasa por tonos intermedios que no estan en ninguna mascara: se cierra para unir las casillas
    n, lab, st, cen = cv2.connectedComponentsWithStats(both); k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); x, y, w, h, area = st[k]
    print(f"zona de color: caja px x={x} y={y} ancho={w} alto={h} area={area}")
    pat = np.zeros(im.shape[:2], np.uint8); pat[lima & (lab == k)] = 255; pat[azul & (lab == k)] = 0; pat = cv2.GaussianBlur(pat, (0, 0), 1.5)
    roi = pat[max(y - 20, 0):y + h + 20, max(x - 20, 0):x + w + 20]; ox, oy = max(x - 20, 0), max(y - 20, 0)
    ok, c = cv2.findChessboardCornersSB(roi, (7, 7), cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        print("(no detecto las 49 esquinas interiores: hay piezas o mano sobre el tablero; uso el CONTORNO exterior con rectas robustas)")
        mask = ((both > 0) & (lab == k)).astype(np.uint8) * 255; cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32); fr = 0.12
        sel = dict(sup=pts[pts[:, 1] < y + fr * h], inf=pts[pts[:, 1] > y + (1 - fr) * h], izq=pts[pts[:, 0] < x + fr * w], der=pts[pts[:, 0] > x + (1 - fr) * w])
        L = {}
        for nm, q in sel.items(): v = cv2.fitLine(q, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel(); L[nm] = (v[:2], v[2:])      # (dir, punto)
        def inter(l1, l2): (d1, p1), (d2, p2) = l1, l2; A = np.array([d1, -d2]).T; s_ = np.linalg.solve(A, p2 - p1); return p1 + s_[0] * d1
        C = np.array([inter(L["sup"], L["izq"]), inter(L["sup"], L["der"]), inter(L["inf"], L["der"]), inter(L["inf"], L["izq"])])               # sup-izq, sup-der, inf-der, inf-izq
        loc = json.load(open(ROOT / "reports/phase5_camera_pnp/localizacion.json")); K, D, _, _ = load_intrinsics("global")
        Wc = pixel_a_mundo(C, a.z, K, D, loc["rvec"], loc["tvec_mm"])[:, :2]; cen_w = Wc.mean(0); ancho = (np.linalg.norm(Wc[1] - Wc[0]) + np.linalg.norm(Wc[2] - Wc[3])) / 2; alto = (np.linalg.norm(Wc[3] - Wc[0]) + np.linalg.norm(Wc[2] - Wc[1])) / 2
        ang = np.degrees(np.arctan2(*(Wc[1] - Wc[0])[::-1])); print(f"esquinas exteriores (mundo, mm; sup-izq, sup-der, inf-der, inf-izq): {np.round(Wc, 1).tolist()}")
        print(f"CENTRO del tablero en el mundo: x={cen_w[0]:.1f} mm, y={cen_w[1]:.1f} mm   (previsto x=0, y=225)")
        print(f"TAMANO del tablero: {ancho:.1f} x {alto:.1f} mm   (previsto 264 x 224)  -> casilla {ancho/8:.2f} x {alto/8:.2f} mm (previsto 33 x 28)")
        print(f"GIRO respecto al eje X del mundo: {ang:.2f} grados")
        if a.guardar:
            o = im.copy()
            for p_ in C: cv2.circle(o, (int(p_[0]), int(p_[1])), 8, (0, 0, 255), -1)
            cv2.polylines(o, [C.astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 2); cv2.imwrite(a.guardar, cv2.resize(o, (1280, 720)))
        json.dump(dict(centro_mm=cen_w.tolist(), ancho_mm=float(ancho), alto_mm=float(alto), giro_deg=float(ang), esquinas_px=C.tolist(), esquinas_mm=Wc.tolist()), open(ROOT / "reports/phase5_handeye/tablero_papel_medido.json", "w")); return
    c = c.reshape(-1, 2) + np.array([ox, oy], np.float32); P = c.reshape(7, 7, 2)
    if P[0, 0, 1] > P[6, 0, 1]: P = P[::-1]
    if P[0, 0, 0] > P[0, 6, 0]: P = P[:, ::-1]                                                               # fila 0 = arriba (lejos de la camara... rango 8), columna 0 = izquierda
    loc = json.load(open(ROOT / "reports/phase5_camera_pnp/localizacion.json")); K, D, _, _ = load_intrinsics("global")
    W = pixel_a_mundo(P.reshape(-1, 2), a.z, K, D, loc["rvec"], loc["tvec_mm"]).reshape(7, 7, 3)
    # en el mundo: x (derecha de la base mirando +Y), y hacia delante. Ajuste: casilla = distancia media entre esquinas vecinas
    dx = np.linalg.norm(np.diff(W[:, :, :2], axis=1), axis=2).mean(); dy = np.linalg.norm(np.diff(W[:, :, :2], axis=0), axis=2).mean()
    cen_w = W[3, 3, :2]                                                                                       # esquina interior central = centro del tablero (4 casillas a cada lado)
    ang = np.degrees(np.arctan2(*(W[3, 6, :2] - W[3, 0, :2])[::-1]))
    print(f"esquinas interiores detectadas: 49 | centro del tablero (esquina central) en mundo: x={cen_w[0]:.1f} mm, y={cen_w[1]:.1f} mm   (previsto: x=0, y=225)")
    print(f"tamano de casilla medido: {dx:.1f} (entre esquinas a lo largo de una FILA, ancho) x {dy:.1f} mm (a lo largo de una COLUMNA, alto)   (previsto 33 x 28)")
    print(f"giro del tablero respecto a los ejes del mundo: {ang:.2f} grados")
    if a.guardar:
        o = im.copy()
        for p in P.reshape(-1, 2): cv2.circle(o, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1)
        cv2.imwrite(a.guardar, cv2.resize(o, (1280, 720)))
    json.dump(dict(centro_mm=cen_w.tolist(), casilla_ancho_mm=float(dx), casilla_alto_mm=float(dy), giro_deg=float(ang), esquinas_px=P.reshape(-1, 2).tolist(), esquinas_mm=W.reshape(-1, 3).tolist()), open(ROOT / "reports/phase5_handeye/tablero_papel_medido.json", "w"))

if __name__ == "__main__": main()
