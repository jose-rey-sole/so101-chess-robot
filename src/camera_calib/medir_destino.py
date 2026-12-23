#!/usr/bin/env python3
"""MEDICION AUTOMATICA DEL DESTINO con la camara fija (robot aparcado): centro de la casilla por sus BORDES visibles (izq/der/arriba, abajo = arriba + ancho; escala local = ancho/28.75 mm)
y centro de la BASE del peon (circulo ajustado por RANSAC al contorno de la silueta). Convencion modo negras: derecha = -X, abajo = +Y.
  ./py.sh camera_calib/medir_destino.py h1 [--image f.jpg] [--comp_used X Y] [--apply] [--gain 0.8]
--apply: nuevo parche = parche usado - gain*error (mm), guardado en reports/phase5_handeye/comp_destino_vs.json con historial (tope de seguridad 8 mm por correccion)."""
import os, sys, json, argparse, time, urllib.request
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
from verificar_fija import board_lattice, centers, pawn_blob
from medir_casilla import medir, SQ_MM
PATCH = ROOT / "reports/phase5_handeye/comp_destino_vs.json"; LAT = ROOT / "reports/phase5_handeye/lattice_fija_px.npy"

def fit_circle_ransac(pts, r_lo, r_hi, iters=1500, tol=1.6, seed=0):
    rng = np.random.default_rng(seed); best = None
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        A = np.array([[b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]]]) * 2.0
        if abs(np.linalg.det(A)) < 1e-6: continue
        rhs = np.array([b @ b - a @ a, c @ c - a @ a]); ctr = np.linalg.solve(A, rhs); r = np.linalg.norm(a - ctr)
        if not (r_lo <= r <= r_hi): continue
        inl = np.abs(np.linalg.norm(pts - ctr, axis=1) - r) < tol
        if best is None or inl.sum() > best[0]: best = (int(inl.sum()), ctr, r, inl)
    if best is None: return None
    n, ctr, r, inl = best; q = pts[inl]                                              # refinado por minimos cuadrados con los inliers
    A = np.c_[2 * q, np.ones(len(q))]; sol = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]; ctr = sol[:2]; r = float(np.sqrt(sol[2] + ctr @ ctr))
    ang = np.degrees(np.arctan2(*(q - ctr)[:, ::-1].T)); span = float(np.ptp(np.unwrap(np.radians(np.sort(ang))) ) * 180 / np.pi)
    return ctr, r, int(inl.sum()), len(pts)

def _fail(img, ctr, save, msg):
    if not save: return
    cx, cy = int(ctr[0]), int(ctr[1]); z = cv2.resize(img[max(cy - 110, 0):cy + 110, max(cx - 125, 0):cx + 125], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    cv2.putText(z, msg, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3); cv2.imwrite(save, z)

def medir_destino(img, sq, save=None):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); P = np.load(LAT) if LAT.exists() else board_lattice(gray)
    C, _ = centers(P); ctr0 = C[(sq[0], int(sq[1]))]
    got, paw = medir(img, ctr0[0], ctr0[1])
    L, R, T = got["izq"][0], got["der"][0], got["arriba"][0]; ok = (L is not None and R is not None and T is not None and got["izq"][1] >= 5 and got["der"][1] >= 3 and got["arriba"][1] >= 5)
    if ok: w = R - L; B = T + w; ctr = np.array([(L + R) / 2, (T + B) / 2]); px_mm = w / SQ_MM; conf = "bordes"
    else: ctr = np.array(ctr0, float); px_mm = 3.25; conf = "RED (bordes insuficientes)"
    r = pawn_blob(img, ctr)
    if r is None or os.environ.get("USAR_RESTA") == "1":                                                          # sin pieza por color (p.ej. NEGRA) -> resta de fondo respecto al tablero vacio
        try:
            from ocupacion import blob_por_resta; r2 = blob_por_resta(img, ctr); r = r2 if r2 is not None else r
        except Exception: pass
    if r is None: _fail(img, ctr, save, f'{sq}: NO VEO LA PIEZA en la casilla'); return None
    _, cnt = r; pts = cnt.reshape(-1, 2).astype(float)
    cen = pts.mean(0); out = cen - np.array([960.0, 540.0]); out /= (np.linalg.norm(out) + 1e-9)       # la cabeza (alta) se desplaza por paralaje hacia FUERA del centro de la imagen: se descartan los puntos del lado exterior y se ajusta solo la base
    keep = pts[(pts - cen) @ out < 0.15 * 13.4 * px_mm]
    fit = fit_circle_ransac(keep if len(keep) > 40 else pts, 10.5 * px_mm, 15.0 * px_mm)
    if fit is None: _fail(img, ctr, save, f'{sq}: no ajusto la base'); return None
    bc, rad, ninl, ntot = fit; d_img = (bc - ctr) / px_mm; err_world = np.array([-d_img[0], d_img[1]])
    out = dict(sq=sq, centro_px=ctr.tolist(), base_px=bc.tolist(), radio_mm=rad / px_mm, escala_px_mm=px_mm, err_world_mm=err_world.tolist(), confianza=conf, inliers=f"{ninl}/{ntot}")
    if save:
        o = img.copy(); cv2.drawContours(o, [cnt], -1, (0, 255, 0), 1); cv2.circle(o, tuple(int(v) for v in bc), int(rad), (255, 0, 255), 1); cv2.drawMarker(o, tuple(int(v) for v in bc), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.drawMarker(o, tuple(int(v) for v in ctr), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        if ok: cv2.rectangle(o, (int(L), int(T)), (int(R), int(B)), (0, 0, 255), 1)
        cx, cy = int(ctr[0]), int(ctr[1]); z = o[max(cy - 110, 0):cy + 110, max(cx - 125, 0):cx + 125]; cv2.imwrite(save, cv2.resize(z, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
    return out

def fetch(url="http://127.0.0.1:8766/fixed_raw.jpg"):
    return cv2.imdecode(np.frombuffer(urllib.request.urlopen(url, timeout=5).read(), np.uint8), cv2.IMREAD_COLOR)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("square"); ap.add_argument("--image"); ap.add_argument("--out", default="medir_destino.jpg"); ap.add_argument("--comp_used", type=float, nargs=2)
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--gain", type=float, default=None, help="por defecto ADAPTATIVA: 1.0 si el error > 4 mm (confiar en la medida), 0.8 si es menor (filtrar ruido)"); a = ap.parse_args()
    img = cv2.imread(a.image) if a.image else fetch(); sq = (a.square[0], int(a.square[1])); m = medir_destino(img, sq, save=a.out)
    if m is None: raise SystemExit("MEDIDA FALLIDA: no veo la pieza o no ajusto la base")
    e = np.array(m["err_world_mm"]); print(f"{a.square}: casilla [{m['confianza']}] centro {np.round(m['centro_px'],1)} px | base del peon {np.round(m['base_px'],1)} px (radio {m['radio_mm']:.1f} mm, inliers {m['inliers']}) | ERROR de la pieza respecto al centro: dx={e[0]:+.1f} mm, dy={e[1]:+.1f} mm (|{np.hypot(*e):.1f}| mm)")
    if a.apply:
        if m["confianza"] != "bordes": raise SystemExit("no se aplica: bordes de casilla insuficientes")
        if np.hypot(*e) > 25.0: raise SystemExit("no se aplica: error > 25 mm (probable medida mala)")
        if not (10.5 <= m["radio_mm"] <= 15.5): raise SystemExit(f"no se aplica: radio de la base {m['radio_mm']:.1f} mm fuera de 10.5-15.5 (ajuste dudoso)")
        if a.comp_used is None: raise SystemExit("--apply necesita --comp_used X Y (la compensacion con la que se coloco)")
        j = json.load(open(PATCH))
        if a.square in j.get('bloqueadas', []): print(f"parche {a.square}: BLOQUEADO (hub): no se modifica; error medido {np.hypot(*e):.1f} mm"); return
        gain = a.gain if a.gain is not None else (1.0 if np.hypot(*e) > 4.0 else 0.8); new = (np.array(a.comp_used) - gain * e).round(1).tolist(); hist = j.setdefault("historial_" + a.square, [])
        hist.append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), usado=list(a.comp_used), error=np.round(e, 2).tolist(), nuevo=new)); j[a.square] = new; json.dump(j, open(PATCH, "w"), indent=1, ensure_ascii=False)
        print(f"parche {a.square}: {list(a.comp_used)} -> {new} mm (ganancia {gain})")

if __name__ == "__main__": main()
