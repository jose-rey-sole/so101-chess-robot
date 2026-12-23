#!/usr/bin/env python3
"""ERROR DE LA PUNTA con el PROPIO TABLERO (sin ChArUco ni camara fija), v2 por RECTAS: en la foto de muneca (pads abiertos a altura de agarre) ajusta rectas a las lineas de union amarillo/violeta del damero
(dos familias, cada recta con cientos de pixeles de borde), las cruza para obtener las esquinas, ajusta la rejilla 33x28 mm (homografia), resuelve el PnP del tablero, proyecta las puntas de los pads al plano
y da el error TCP-centro (mundo, mm). Dos estimaciones del centro de la casilla objetivo: GLOBAL (homografia de todas las esquinas) y LOCAL (diagonales de las intersecciones de las 4 rectas que la rodean).
PRIOR: punto del suelo bajo el TCP ~ (520,345) px, ~8.2 px/mm, orientacion del damero por la direccion radial de la casilla (derecha de la imagen = tangencial (-ry,rx), abajo = radial hacia fuera).
  ./py.sh camera_calib/medir_punta_tablero.py CASILLA INCLINACION_deg FOTO.jpg [--out overlay.jpg]"""
import sys, argparse
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
from localize_platform import load_intrinsics
from chess_board import Board; from so101_kin import load_config
ap = argparse.ArgumentParser(); ap.add_argument("sq"); ap.add_argument("tilt", type=float); ap.add_argument("img"); ap.add_argument("--out", default=None); ap.add_argument("--h_tip", type=float, default=9.6)
ap.add_argument("--p0", type=float, nargs=2, default=[520.0, 345.0]); ap.add_argument("--scale", type=float, default=8.2); ap.add_argument("--min_lines", type=int, default=2); ap.add_argument("--pad_dil", type=int, default=9); ap.add_argument("--band0", type=float, default=24.0); ap.add_argument("--no_borde", dest="borde", action="store_false"); ap.add_argument("--min_along", type=float, default=70.0); ap.add_argument("--min_pts", type=int, default=35); a = ap.parse_args()
SX, SY = 33.0, 28.0; K, D, _, _ = load_intrinsics("wrist"); img = cv2.undistort(cv2.imread(a.img), K, D); H, W = img.shape[:2]; sq = a.sq
bxy = np.array(Board(load_config(), "black").square_center(sq)[:2]) * 1000.0; rh = bxy / np.linalg.norm(bxy); th = np.array([-rh[1], rh[0]])
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); h_, s_, v_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
yel = ((h_ >= 14) & (h_ <= 32) & (s_ > 80) & (v_ > 60)).astype(np.uint8); vio = ((h_ >= 118) & (h_ <= 160) & (s_ > 35) & (v_ > 60)).astype(np.uint8)
red = (((h_ < 8) | (h_ > 172)) & (s_ > 150) & (v_ > 70)).astype(np.uint8); blk = ((v_ < 75) & (s_ < 130)).astype(np.uint8); pads = cv2.dilate(red | blk, np.ones((a.pad_dil, a.pad_dil), np.uint8)) > 0       # pads (cuerpo rojo y goma negra) y su borde
k5 = np.ones((5, 5), np.uint8); wood = (((h_ <= 13) | (h_ >= 172)) & (s_ > 70) & (v_ > 35)).astype(np.uint8); E_yv = (cv2.dilate(yel, k5) & cv2.dilate(vio, k5)) > 0; E_bd = (cv2.dilate(yel | vio, k5) & cv2.dilate(wood, k5)) > 0 if a.borde else np.zeros_like(E_yv)       # E_bd: borde exterior del tablero (damero contra madera)
E = E_yv | E_bd; E &= ~pads; E[:6] = E[-6:] = False; E[:, :6] = E[:, -6:] = False                                  # transiciones amarillo<->violeta (no madera, ni ChArUco, ni pads)
ey, ex = np.nonzero(E); EP = np.c_[ex, ey].astype(np.float64); print(f"{sq}: {len(EP)} pixeles de borde amarillo/violeta")
def pix_prior(d): return np.array(a.p0) + a.scale * np.array([np.asarray(d, float) @ th, np.asarray(d, float) @ rh])
class Map:                                                                                                   # mapa mm(mundo, centrado en la casilla) -> pixel
    def __init__(self, f): self.f = f
    def __call__(self, d): return self.f(d)
Hm = Map(pix_prior)
fam = {"x": [16.5 + SX * k for k in range(-6, 6)], "y": [14.0 + SY * l for l in range(-6, 6)]}                 # x: lineas de dX constante (a lo largo de Y); y: lineas de dY constante
def seg(famn, c, Hm): return (Hm((c, -400.0)), Hm((c, 400.0))) if famn == "x" else (Hm((-400.0, c)), Hm((400.0, c)))
def ajusta(Hm, band):
    L = {}
    for fn in ("x", "y"):
        for c in fam[fn]:
            A, B = seg(fn, c, Hm); u = (B - A) / np.linalg.norm(B - A); dist = (EP - A) @ np.array([-u[1], u[0]]); sel = np.abs(dist) < band
            if sel.sum() < a.min_pts: continue
            P = EP[sel]; along = (P - A) @ u
            if along.max() - along.min() < a.min_along: continue                                                  # recta con poco recorrido visible: no fiable
            v = cv2.fitLine(P.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel(); d_, p_ = v[:2].astype(float), v[2:].astype(float); res = np.abs((P - p_) @ np.array([-d_[1], d_[0]]))
            L[(fn, c)] = (d_, p_, int(sel.sum()), float(np.sqrt((res ** 2).mean())), float(along.max() - along.min()))
    return L
def inter(l1, l2): d1, p1 = l1[0], l1[1]; d2, p2 = l2[0], l2[1]; M = np.array([d1, -d2]).T; return None if abs(np.linalg.det(M)) < 1e-3 else p1 + np.linalg.solve(M, p2 - p1)[0] * d1
def esquinas(L):
    out = []
    for (fx, cx), lx in L.items():
        if fx != "x": continue
        for (fy, cy), ly in L.items():
            if fy != "y": continue
            p = inter(lx, ly)
            if p is not None and -350 <= p[0] < W + 350 and -350 <= p[1] < H + 350: out.append((np.array([cx, cy]), p))
    return out
band = a.band0
for it in range(4):
    L = ajusta(Hm, band); co = esquinas(L); nx = sum(1 for k in L if k[0] == "x"); ny = sum(1 for k in L if k[0] == "y")
    print(f"  iteracion {it}: rectas x={nx} y={ny}, esquinas {len(co)}")
    if nx < a.min_lines or ny < a.min_lines or len(co) < 4: raise SystemExit(f"{sq}: rectas insuficientes (x={nx}, y={ny}); no puedo medir")
    src = np.array([c[0] for c in co], np.float32); dst = np.array([c[1] for c in co], np.float32); Hh, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    Hh = cv2.findHomography(src[inl.ravel() > 0], dst[inl.ravel() > 0], 0)[0] if inl is not None and inl.sum() >= 4 else Hh
    Hm = Map((lambda Hh_: (lambda d: (lambda w: w[:2] / w[2])(Hh_ @ np.array([d[0], d[1], 1.0])))) (Hh)); band = max(10, band * 0.6)
L = ajusta(Hm, 10); co = esquinas(L); src = np.array([c[0] for c in co], np.float64); dst = np.array([c[1] for c in co], np.float64)
Hh, inl = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), cv2.RANSAC, 2.5); inl = inl.ravel() > 0; Hh = cv2.findHomography(src[inl].astype(np.float32), dst[inl].astype(np.float32), 0)[0]
Hm = Map((lambda Hh_: (lambda d: (lambda w: w[:2] / w[2])(Hh_ @ np.array([d[0], d[1], 1.0])))) (Hh)); rms_l = np.sqrt(np.mean([v[3] ** 2 for v in L.values()]))
Hinv = np.linalg.inv(Hh); a_mm = lambda px_: (lambda w: w[:2] / w[2])(Hinv @ np.array([px_[0], px_[1], 1.0]))                    # pixel -> mm del tablero (centrado en la casilla objetivo)
rep = float(np.mean([np.linalg.norm(Hm(src[i]) - dst[i]) for i in range(len(src)) if inl[i]]))                                    # error medio de reproyeccion de la rejilla (px)
CSTAR = np.array([520.5, 345.6 - 2.4 * (a.tilt - 11.5)])                                                                       # pixel del suelo bajo el TCP (calibrado con 8 capturas ChArUco; depende de la inclinacion)
cc_ = np.array([[16.5, 14], [-16.5, 14], [-16.5, -14], [16.5, -14]], float)
# estimacion LOCAL: intersecciones de las 4 rectas que rodean a la casilla objetivo (si las 4 se ajustaron)
loc = None; lk = [("x", 16.5), ("y", 14.0), ("x", -16.5), ("y", -14.0)]
if all(k in L for k in lk):
    q = [inter(L[lk[0]], L[lk[1]]), inter(L[lk[2]], L[lk[1]]), inter(L[lk[2]], L[lk[3]]), inter(L[lk[0]], L[lk[3]])]
    if all(p is not None for p in q): q = np.array(q); dg = np.linalg.solve(np.array([q[2] - q[0], -(q[3] - q[1])]).T, q[1] - q[0]); loc = dict(q=q, cpx=q[0] + dg[0] * (q[2] - q[0]))
# pads: puntas (solo para dibujar)
n, lab, st, cen = cv2.connectedComponentsWithStats(red); ks = sorted([k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > 3000 and st[k, cv2.CC_STAT_TOP] <= 2], key=lambda k: -st[k, cv2.CC_STAT_AREA])[:2]; tips = []
for k in sorted(ks, key=lambda k: cen[k][0]): ys, xs = np.nonzero(lab == k); yb = ys.max(); sel = ys >= yb - 6; tips.append((float(xs[sel].mean()), float(yb - 3)))
tcp = a_mm(CSTAR); cen_l = np.zeros(2); e = tcp - cen_l; spans = f"x={[round(v[3],1) for k,v in L.items() if k[0]=='x']} y={[round(v[3],1) for k,v in L.items() if k[0]=='y']}"
print(f"{sq}: {len(L)} rectas (RMS {rms_l:.2f} px), {int(inl.sum())}/{len(co)} esquinas en la rejilla, reproyeccion de la rejilla {rep:.2f} px | escala local {np.sqrt(abs(np.linalg.det(Hh[:2,:2]))):.2f} px/mm")
esc = float(np.sqrt(abs(np.linalg.det(Hh[:2, :2])))); n_c = int(inl.sum()); calidad = "ok"
f_i, r_i = "abcdefgh".index(sq[0]), int(sq[1]); tcol = -1 if ((f_i + r_i - 1) % 2 == 0) else 1                                          # color esperado de la casilla objetivo: violeta (-1) si es oscura
qc_ = Hm(np.zeros(2)); xx, yy = int(qc_[0]), int(qc_[1]); pat = (yel.astype(int) - vio.astype(int))[max(yy - 9, 0):yy + 10, max(xx - 9, 0):xx + 10] if (0 <= xx < W and 0 <= yy < H) else np.zeros((1, 1))
col_med = float(pat.mean()) if pat.size else 0.0
if not (7.0 <= esc <= 9.4): calidad = f"INVALIDA: escala {esc:.1f} px/mm fuera de 7.0-9.4 (rectas espurias)"
elif abs(col_med) > 0.3 and np.sign(col_med) != tcol: calidad = f"INVALIDA: paridad de color (centro de la casilla {'amarillo' if col_med > 0 else 'violeta'}, se esperaba {'amarillo' if tcol > 0 else 'violeta'}): rejilla desplazada una casilla"
elif np.hypot(*e) > 22.0: calidad = f"INVALIDA: error {np.hypot(*e):.0f} mm > 22 mm (posible desfase de rejilla)"
elif n_c < 6 or rms_l > 4.5: calidad = f"BAJA CONFIANZA: {n_c} esquinas, RMS de rectas {rms_l:.1f} px"
print(f"{sq}: calidad {calidad}")
if calidad.startswith("INVALIDA"): print(f"{sq}: medida descartada"); raise SystemExit(3)
print(f"{sq}: ERROR TCP-centro (mundo) eX={e[0]:+.1f} eY={e[1]:+.1f} mm  (|e|={np.hypot(*e):.1f} mm) [tablero]")
if loc is not None:
    cw = a_mm(loc["cpx"]); eloc = tcp - cw; dif = cw - cen_l; print(f"{sq}: [local, 4 rectas de la casilla] centro difiere de la rejilla ({dif[0]:+.1f}, {dif[1]:+.1f}) mm | ERROR local eX={eloc[0]:+.1f} eY={eloc[1]:+.1f} mm" + ("  <-- DUDOSO (>1.5 mm)" if np.hypot(*dif) > 1.5 else "  (coincide)"))
else: print(f"{sq}: [local] alguna de las 4 rectas de la casilla no esta visible; solo estimacion global")
if a.out:
    o = img.copy()
    for (fn, c), (d_, p_, n_, r_, sp) in L.items(): cv2.line(o, tuple((p_ - 1500 * d_).astype(int)), tuple((p_ + 1500 * d_).astype(int)), (0, 255, 0), 1)
    for p in dst[inl]: cv2.circle(o, (int(p[0]), int(p[1])), 7, (0, 255, 0), 2)
    q4 = [Hm(c) for c in cc_]; cv2.polylines(o, [np.array(q4, np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), 3); qc = Hm(cen_l); cv2.drawMarker(o, (int(qc[0]), int(qc[1])), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 44, 4)
    qt = CSTAR; cv2.drawMarker(o, (int(qt[0]), int(qt[1])), (255, 0, 255), cv2.MARKER_CROSS, 44, 4); cv2.arrowedLine(o, (int(qt[0]), int(qt[1])), (int(qc[0]), int(qc[1])), (0, 0, 255), 3, tipLength=0.25)
    if loc is not None: cv2.polylines(o, [loc["q"].astype(np.int32).reshape(-1, 1, 2)], True, (0, 140, 255), 2); cv2.drawMarker(o, (int(loc["cpx"][0]), int(loc["cpx"][1])), (0, 140, 255), cv2.MARKER_STAR, 36, 3)
    for t in tips: cv2.drawMarker(o, (int(t[0]), int(t[1])), (0, 255, 0), cv2.MARKER_CROSS, 26, 3)
    cv2.putText(o, f"[tablero v2] error TCP-centro: eX={e[0]:+.1f} eY={e[1]:+.1f} mm  |e|={np.hypot(*e):.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3); cv2.imwrite(a.out, o)
