#!/usr/bin/env python3
"""SERVO VISUAL del DESTINO (percepcion): posicion de la BASE de la pieza (blanca) respecto al CENTRO de la casilla donde esta, con la camara de muneca.
  ./py.sh control/vs_place.py [--image f.jpg]      (solo mide; no mueve el robot)
1) Esquinas del cuadriculado = puntos de silla (cuatro cuadrantes alternando oscuro/claro) alrededor del centro de cada candidato (Harris + prueba de cuadrantes + subpixel).
2) Retıcula: vectores base a (aprox. horizontal) y b (aprox. vertical) de la imagen a partir de las diferencias entre esquinas vecinas; origen por mediana. 
3) Pieza blanca: mayor mancha clara; la BASE = su 45 % inferior; su centroide se pasa a coordenadas de la reticula -> la celda que lo contiene -> centro de esa celda.
4) Error = centroide de la base - centro de la celda, en mm del plano del tablero (1 casilla = square_m de config), en los ejes derecha/abajo de la imagen."""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))

def saddles(gray, r=28, contrast=45, hthr=0.04):
    """esquinas del cuadriculado: maximos de Harris fuertes (incluye cruces en X y uniones en T/L del borde del tablero), con subpixel; se descartan los bordes de la imagen."""
    g = cv2.GaussianBlur(gray, (0, 0), 2.0).astype(np.float32); R = cv2.cornerHarris(g, 9, 5, 0.04); m = (R > hthr * R.max()).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m); pts = []
    for k in range(1, n):
        cx, cy = cen[k]
        if cx < r + 2 or cy < r + 2 or cx > g.shape[1] - r - 3 or cy > g.shape[0] - r - 3: continue
        pts.append((cx, cy))
    if not pts: return np.zeros((0, 2), np.float32)
    P = np.array(pts, np.float32).reshape(-1, 1, 2); P = cv2.cornerSubPix(gray, P, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)); return P.reshape(-1, 2)

def lattice(P, amin=150, amax=300, bmin=130, bmax=260, tol=10):
    """reticula por RANSAC: hipotesis a (vecino casi horizontal) y b (casi vertical) desde un mismo punto; gana la que mas esquinas explica."""
    if len(P) < 4: return None
    best = None
    for i in range(len(P)):
        D = P - P[i]; d = np.linalg.norm(D, axis=1); ang = np.degrees(np.arctan2(D[:, 1], D[:, 0]))
        ca = np.where((d > amin) & (d < amax) & ((np.abs(ang) < 35) | (np.abs(ang) > 145)))[0]; cb = np.where((d > bmin) & (d < bmax) & (np.abs(ang) > 55) & (np.abs(ang) < 125))[0]
        for ja in ca:
            for jb in cb:
                a, b = D[ja] * (1 if D[ja][0] > 0 else -1), D[jb] * (1 if D[jb][1] > 0 else -1); B = np.array([a, b]).T
                if abs(np.linalg.det(B)) < 0.5 * np.linalg.norm(a) * np.linalg.norm(b): continue
                st = np.linalg.solve(B, (P - P[i]).T).T; err = np.linalg.norm((B @ (st - np.round(st)).T).T, axis=1); n_in = int((err < tol).sum())
                if best is None or n_in > best[0]: best = (n_in, i, a, b)
    if best is None or best[0] < 4: return None
    n_in, i, a, b = best; B = np.array([a, b]).T
    for _ in range(3):                                                        # refinar a, b, origen por minimos cuadrados con los inliers
        st = np.linalg.solve(B, (P - P[i]).T).T; k = np.round(st); err = np.linalg.norm((B @ (st - k).T).T, axis=1); inl = err < tol
        if inl.sum() < 4: break
        M = np.c_[k[inl], np.ones(inl.sum())]; sol, *_ = np.linalg.lstsq(M, P[inl], rcond=None); B = np.array([sol[0], sol[1]]).T; P0 = sol[2]; P = P; i_pt = P0
        st = np.linalg.solve(B, (P - P0).T).T; k = np.round(st); err = np.linalg.norm((B @ (st - k).T).T, axis=1)
    else: pass
    o = sol[2] if 'sol' in dir() else P[i]; a, b = B[:, 0], B[:, 1]
    st = np.linalg.solve(B, (P - o).T).T; res = np.linalg.norm((B @ (st - np.round(st)).T).T, axis=1)
    return dict(a=a, b=b, o=o, resid_px=float(np.median(res[res < tol])) if (res < tol).any() else 99.0, n=int((res < tol).sum()))

def white_base(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); m = ((hsv[..., 2] > 190) & (hsv[..., 1] > 22) & (hsv[..., 1] < 85) & (hsv[..., 0] > 95) & (hsv[..., 0] < 135)).astype(np.uint8) * 255      # blanco azulado de la pieza (el brillo de la madera es casi sin saturacion y de otro tono)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)); m[:, :300] = np.where(False, 0, m[:, :300]) if False else m[:, :300]
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cnts = [c for c in cnts if cv2.contourArea(c) > 8000 and 280 < cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] / 2 < 760]
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea); x, y, w, h = cv2.boundingRect(c); mask = np.zeros(m.shape, np.uint8); cv2.drawContours(mask, [c], -1, 255, -1); mask[:y + int(0.55 * h), :] = 0
    M = cv2.moments(mask, True)
    if M["m00"] < 2000: return None
    return dict(u=float(M["m10"] / M["m00"]), v=float(M["m01"] / M["m00"]), w=float(w), h=float(h), contour=c)

def measure(img, square_mm=28.75, save=None):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); P = saddles(gray); L = lattice(P); W = white_base(img)
    if L is None: return dict(ok=False, why=f"reticula no detectada ({len(P)} esquinas candidatas)", corners=P)
    if W is None: return dict(ok=False, why="no veo la pieza blanca", corners=P)
    B = np.array([L["a"], L["b"]]).T; st = np.linalg.solve(B, np.array([W["u"], W["v"]]) - L["o"]); cell = np.floor(st); ctr_st = cell + 0.5; err_st = st - ctr_st               # en casillas
    ctr_px = L["o"] + B @ ctr_st; err_px = np.array([W["u"], W["v"]]) - ctr_px; err_mm = err_st * square_mm                                       # mm sobre las dos direcciones de la reticula
    # a mm en los ejes derecha/abajo de la imagen: la reticula puede ir algo girada; proyectamos el vector error (px) con la escala local de cada eje
    sx, sy = np.linalg.norm(L["a"]) / square_mm, np.linalg.norm(L["b"]) / square_mm; e_right = err_px[0] / sx; e_down = err_px[1] / sy
    out = dict(ok=True, e_right_mm=float(e_right), e_down_mm=float(e_down), err_lattice_mm=err_mm.tolist(), base_px=(W["u"], W["v"]), cell_center_px=ctr_px.tolist(), a=L["a"].tolist(), b=L["b"].tolist(), n_corners=int(len(P)), n_lattice=L["n"], resid_px=L["resid_px"], corners=P)
    if save:
        v = img.copy()
        for p in P: cv2.circle(v, (int(p[0]), int(p[1])), 7, (0, 255, 0), 2)
        for i in (-1, 0, 1, 2):
            for j in (-1, 0, 1, 2):
                q = L["o"] + i * L["a"] + j * L["b"]; cv2.circle(v, (int(q[0]), int(q[1])), 4, (255, 255, 0), -1)
        cv2.circle(v, (int(ctr_px[0]), int(ctr_px[1])), 10, (0, 0, 255), 3); cv2.circle(v, (int(W["u"]), int(W["v"])), 10, (0, 255, 255), -1); cv2.line(v, (int(W["u"]), int(W["v"])), (int(ctr_px[0]), int(ctr_px[1])), (255, 0, 255), 2); cv2.imwrite(save, v)
    return out

def subgrid(gray):
    """mayor subrejilla de esquinas interiores detectable (tamano decreciente) con el detector por sectores; devuelve matriz [fila, col, xy] en px"""
    gb = cv2.GaussianBlur(gray, (0, 0), 1.5)
    for size in [(4, 3), (3, 4), (3, 3), (4, 2), (2, 4), (3, 2), (2, 3), (2, 2)]:
        ok, c = cv2.findChessboardCornersSB(gb, size, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok: return c.reshape(size[1], size[0], 2), size
    return None, None

def measure_world(img, xh, dn, square_mm=28.75, save=None):
    """error de la BASE de la pieza respecto al centro de su casilla, en el MUNDO (mm): subrejilla de esquinas -> base (a, b) -> celda de la pieza -> vector error en px ->
    coordenadas de celda -> mm sobre los ejes del tablero -> mundo con los ejes derecha/abajo de la imagen (xh, dn: vectores del mundo)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); C, size = subgrid(gray); W = white_base(img)
    if C is None: return dict(ok=False, why="sin subrejilla de esquinas")
    if W is None: return dict(ok=False, why="no veo la pieza blanca")
    ni, nj = C.shape[1], C.shape[0]; gx, gy = np.meshgrid(np.arange(ni), np.arange(nj)); ideal = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
    Hm, _ = cv2.findHomography(ideal, C.reshape(-1, 2), 0); Hi = np.linalg.inv(Hm)           # homografia ideal(celdas) <-> imagen: modela la perspectiva (mejor que una base afin al extrapolar una celda)
    def px(s_, t_): q = Hm @ np.array([s_, t_, 1.0]); return q[:2] / q[2]
    uv = np.array([W["u"], W["v"], 1.0]); st = Hi @ uv; st = st[:2] / st[2]; cell = np.floor(st); err_cells = st - (cell + 0.5); ctr = px(*(cell + 0.5))
    a = px(cell[0] + 1.5, cell[1] + 0.5) - px(cell[0] - 0.5, cell[1] + 0.5); b = px(cell[0] + 0.5, cell[1] + 1.5) - px(cell[0] + 0.5, cell[1] - 0.5)       # vectores de celda LOCALES (px por celda)
    a, b = a / 2.0, b / 2.0
    def wdir(v): w = (v[0] / (np.linalg.norm(a) / square_mm)) * xh + (v[1] / (np.linalg.norm(b) / square_mm)) * dn; return w / np.linalg.norm(w)
    err_world = err_cells[0] * square_mm * wdir(a) + err_cells[1] * square_mm * wdir(b)
    if save:
        v = img.copy()
        for p in C.reshape(-1, 2): cv2.circle(v, (int(p[0]), int(p[1])), 7, (0, 255, 0), 2)
        cv2.circle(v, (int(ctr[0]), int(ctr[1])), 10, (0, 0, 255), 3); cv2.circle(v, (int(W["u"]), int(W["v"])), 10, (0, 255, 255), -1); cv2.line(v, (int(W["u"]), int(W["v"])), (int(ctr[0]), int(ctr[1])), (255, 0, 255), 2); cv2.imwrite(save, v)
    return dict(ok=True, err_world_mm=err_world.tolist(), err_cells=err_cells.tolist(), grid=size, a=a.tolist(), b=b.tolist(), base_px=(W["u"], W["v"]), cell_center_px=ctr.tolist())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--image", default=None); a = ap.parse_args()
    import handeye_capture as H
    img = cv2.imread(a.image) if a.image else H.grab_wrist(); sq = json.load(open(ROOT.parent / "configs/config.yaml").read()) if False else 28.75
    import vs_pick as VP; tcp_, tilt_, xh_ = VP.state("/dev/ttyACM0")                   # eje derecha de la imagen en el mundo (FK + extrinseca) y abajo = giro de 90 grados
    dn_ = np.array([-xh_[1], xh_[0]]) * (1 if True else -1)
    r = measure_world(img, xh_, dn_, sq, save=str(ROOT / "reports/phase5_handeye/vs_place_ultima.jpg"))
    if not r["ok"]: print("NO OK:", r["why"])
    else: print(f"subrejilla {r['grid']} | error de la base respecto al centro de la casilla (mundo): dx={r['err_world_mm'][0]:+.1f} dy={r['err_world_mm'][1]:+.1f} mm | celdas {np.round(r['err_cells'],2).tolist()}")
    if False: print(f"esquinas {r['n_corners']} (en la reticula {r['n_lattice']}, residuo {r['resid_px']:.1f} px) | base de la pieza respecto al centro de su casilla: derecha {r['e_right_mm']:+.1f} mm, abajo {r['e_down_mm']:+.1f} mm | |a|={np.linalg.norm(r['a']):.0f} px |b|={np.linalg.norm(r['b']):.0f} px")
