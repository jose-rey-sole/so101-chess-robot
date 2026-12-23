#!/usr/bin/env python3
"""MIDE donde caen las PUNTAS de los pads respecto a la casilla, en mm, con la camara de muneca (sin ojo humano).
  ./py.sh camera_calib/tip_footprint.py [--image archivo.jpg] [--pan_deg P] [--tcp_z Z] [--tilt_deg T]
Sin --image, pide el fotograma crudo al visor (http://127.0.0.1:8765/wrist_raw.jpg). Lee pan y z del TCP de reports/live_status.json si faltan.

Metodo: (1) quita la distorsion con K,D de la camara de muneca; (2) segmenta las CASILLAS NEGRAS COMPLETAS (4 esquinas visibles, sin tocar el borde de
la imagen ni los pads); (3) cada una es un cuadrado de 30 mm -> PnP (IPPE_SQUARE) da la pose de la camara respecto a esa casilla; (4) segmenta las 2 puntas
rojas, toma su punto medio, traza el rayo y lo corta con el plano a la ALTURA DE LAS PUNTAS (corrige la perspectiva); (5) posicion de la punta DENTRO de
su casilla (respecto a un centro de casilla; valido si |error| < 15 mm por eje) en ejes del MUNDO (+X derecha desde la base, +Y hacia el tablero).
Varias casillas independientes dan varias estimaciones: si no coinciden, no se da medida. Altura de punta = z_TCP - 10 - 14.5*cos(inclinacion)."""
import argparse, json, sys, urllib.request
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from localize_platform import load_intrinsics
SQ = 30.0


def red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (165, 155, 225), (179, 255, 255)) | cv2.inRange(hsv, (0, 155, 225), (6, 255, 255))
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def find_tips(img):
    m = red_mask(img); cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted([c for c in cnts if cv2.contourArea(c) > 1500], key=cv2.contourArea, reverse=True)[:2]
    if len(cnts) < 2: return None, m
    return np.array([c[c[:, 0, 1].argmax()][0] for c in cnts], np.float64), m


def black_quads(und, pad_mask):
    """cuadrilateros convexos de casillas negras completas -> lista de 4 esquinas (sub-pixel) ordenadas por angulo."""
    gray = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY); H, W = gray.shape
    dark = (gray < 75).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); out = []
    excl = cv2.dilate(pad_mask, np.ones((41, 41), np.uint8))
    for c in cnts:
        if cv2.contourArea(c) < 6000: continue
        ap = cv2.approxPolyDP(c, 0.025 * cv2.arcLength(c, True), True)
        if len(ap) != 4 or not cv2.isContourConvex(ap): continue
        q = ap.reshape(4, 2).astype(np.float32)
        if (q[:, 0] < 6).any() or (q[:, 1] < 6).any() or (q[:, 0] > W - 7).any() or (q[:, 1] > H - 7).any(): continue
        if any(excl[int(y), int(x)] for x, y in q): continue
        if cv2.contourArea(ap) / cv2.contourArea(c) < 0.9: continue
        cs = cv2.cornerSubPix(gray, q.reshape(-1, 1, 2), (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)).reshape(4, 2)
        c0 = cs.mean(0); ang = np.arctan2(cs[:, 1] - c0[1], cs[:, 0] - c0[0]); cs = cs[np.argsort(ang)]
        out.append(cs.astype(np.float64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None); ap.add_argument("--url", default="http://127.0.0.1:8765/wrist_raw.jpg")
    ap.add_argument("--pan_deg", type=float, default=None); ap.add_argument("--tcp_z", type=float, default=None); ap.add_argument("--tilt_deg", type=float, default=0.0)
    ap.add_argument("--save", default=str(ROOT / "reports/phase5_camera_pnp/tip_footprint.jpg"))
    a = ap.parse_args()
    img = cv2.imread(a.image) if a.image else cv2.imdecode(np.frombuffer(urllib.request.urlopen(a.url, timeout=5).read(), np.uint8), cv2.IMREAD_COLOR)
    st = {}
    try: st = json.loads((ROOT / "reports/live_status.json").read_text())
    except Exception: pass
    K, D, size, _ = load_intrinsics("wrist")
    tips, m = find_tips(img)
    if tips is None: raise SystemExit("no se ven las dos puntas rojas")
    und = cv2.undistort(img, K, D); mid = cv2.undistortPoints(tips.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2).mean(0)
    quads = black_quads(und, cv2.undistort(m, K, D)); print(f"casillas negras completas detectadas: {len(quads)}")
    if not quads: raise SystemExit("no hay ninguna casilla negra completa visible: acerca/aleja o mueve la pose")
    z_tcp = a.tcp_z if a.tcp_z is not None else (st.get("tcp_mm") or [0, 0, 40])[2]; h_tip = z_tcp - 10.0 - 14.5 * np.cos(np.radians(a.tilt_deg))
    pan = a.pan_deg if a.pan_deg is not None else (float(np.degrees(np.arctan2(st["tcp_mm"][0], st["tcp_mm"][1]))) if st.get("tcp_mm") else 0.0); p = np.radians(pan)
    right = np.array([-np.cos(p), np.sin(p)]); down = np.array([np.sin(p), np.cos(p)])         # imagen(derecha,abajo) -> mundo (X,Y)
    h = SQ / 2; objsq = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)   # orden exigido por IPPE_SQUARE
    print(f"altura estimada de la punta sobre el tablero: {h_tip:.1f} mm | pan {pan:+.1f} deg\n")
    res = []; vis = und.copy()
    for k, q in enumerate(quads):
        best = None
        for rot in range(4):                                   # 4 ordenes ciclicos posibles de las esquinas (ambiguedad de 90 grados)
            imq = np.roll(q, rot, axis=0)
            ok, rv, tv = cv2.solvePnP(objsq, imq, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok: continue
            pr, _ = cv2.projectPoints(objsq, rv, tv, K, None); e = float(np.sqrt(np.mean((pr.reshape(-1, 2) - imq) ** 2)))
            R, _ = cv2.Rodrigues(rv); C = (-R.T @ tv).ravel()
            if best is None or e < best[0]: best = (e, rv, tv, R, C, imq)
        e, rv, tv, R, C, imq = best; hc = abs(C[2]); ok_h = 60 < hc < 260
        sgn = np.sign(C[2]); d = np.linalg.inv(K) @ np.array([mid[0], mid[1], 1.0]); dw = R.T @ d; s = (sgn * h_tip - C[2]) / dw[2]; P = C + s * dw
        c_img = imq.mean(0); ax_img = []
        for ax in (np.array([h * 1.5, 0, 0]), np.array([0, h * 1.5, 0])):
            q1, _ = cv2.projectPoints(np.array([ax]), rv, tv, K, None); v = q1.reshape(2) - c_img; v = v / np.linalg.norm(v); ax_img.append(v)
        def snap(v):
            w = v[0] * right + v[1] * down; ang = np.degrees(np.arctan2(w[1], w[0])); kk = np.round(ang / 90.0) * 90.0
            return np.array([np.cos(np.radians(kk)), np.sin(np.radians(kk))]), float(((ang - kk + 180) % 360) - 180)
        ex, dx_dev = snap(ax_img[0]); ey, dy_dev = snap(ax_img[1])
        dX = ((P[0] + h) % SQ) - h; dY = ((P[1] + h) % SQ) - h                 # offset de la punta respecto a un centro de casilla (centros en 30k)
        err_w = dX * ex + dY * ey
        res.append(err_w)
        print(f"casilla {k}: reproy {e:.2f} px | camara a {hc:.0f} mm{'' if ok_h else '  (ALTURA IMPLAUSIBLE)'} | punta en marco casilla ({P[0]:+.1f},{P[1]:+.1f}) mm | "
              f"ejes->mundo i:{np.round(ex)} ({dx_dev:+.0f} deg) j:{np.round(ey)} ({dy_dev:+.0f} deg) | error mundo dX={err_w[0]:+.1f} dY={err_w[1]:+.1f} mm")
        cv2.polylines(vis, [imq.astype(np.int32)], True, (0, 255, 0), 3); cv2.putText(vis, str(k), tuple(imq[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    res = np.array(res)
    if len(res) >= 2:
        spread = np.ptp(res, axis=0); print(f"\ndispersion entre casillas: dX {spread[0]:.1f} mm, dY {spread[1]:.1f} mm")
    med = np.median(res, axis=0)
    print(f"=> ERROR de la punta respecto al centro de su casilla (mediana), ejes del MUNDO:  dX = {med[0]:+.1f} mm (+X derecha desde la base)   dY = {med[1]:+.1f} mm (+Y hacia el tablero)   |e| = {np.hypot(*med):.1f} mm")
    cv2.circle(vis, (int(mid[0]), int(mid[1])), 10, (0, 0, 255), -1); cv2.imwrite(a.save, cv2.resize(vis, (960, 540))); print("guardado:", a.save)


if __name__ == "__main__":
    main()
