#!/usr/bin/env python3
"""Error de la PUNTA (TCP) por casilla a partir de las capturas sin pieza de la camara de muneca (reports/calib_punta/CASILLA.jpg) con el ChArUco pegado en el tablero.
  1) PnP del ChArUco en la imagen de muneca -> pose del patron (mm, marco del patron: x der, y abajo en la hoja, z perpendicular).
  2) Puntas de los dos dedos rojos -> rayo -> plano paralelo al patron a la altura de la punta (--h_tip) -> punto medio de la punta en el marco del patron.
  3) Centros de las casillas del tablero en el MISMO marco: homografia patron->camara fija (escala REAL del patron, no la de la pose de la camara) + rejilla del tablero (lattice_fija_px.npy).
  4) error = punta - centro (corrigiendo el desplazamiento horizontal de 15*sin(inclinacion) entre TCP y punta). Parche nuevo = parche usado - error.
  ./py.sh camera_calib/analizar_punta.py d4:11:-1.6:0.0 a8:10:-9.1:14.0 ...     (casilla:inclinacion_deg:parche_x:parche_y)"""
import sys, json, argparse
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
import handeye_capture as H, calibrate_intrinsics as ci
from localize_platform import load_intrinsics
from verificar_fija import centers
ap = argparse.ArgumentParser(); ap.add_argument("items", nargs="+"); ap.add_argument("--h_tip", type=float, default=9.6, help="altura de la punta de los pads sobre el papel (mm)"); ap.add_argument("--fija", default=None); ap.add_argument("--dir", default=str(ROOT / "reports/calib_punta")); a = ap.parse_args()
Kw, Dw, _, _ = load_intrinsics("wrist"); Kg, Dg, _, _ = load_intrinsics("global")
rj = json.load(open(ROOT / "reports/phase5_handeye/charuco_tablero.json")); ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = rj["square_m"], rj["marker_m"], rj["cols"], rj["rows"]; board = ci.make_board()
# --- camara fija: homografia patron(mm) -> pixeles (sin distorsion)
import urllib.request
fim = cv2.imread(a.fija) if a.fija else cv2.imdecode(np.frombuffer(urllib.request.urlopen("http://127.0.0.1:8766/fixed_raw.jpg", timeout=5).read(), np.uint8), cv2.IMREAD_COLOR)
cc, cid, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(cv2.cvtColor(fim, cv2.COLOR_BGR2GRAY)); assert cc is not None and len(cc) > 40, "la camara fija no ve el ChArUco"
obj = board.getChessboardCorners()[cid.ravel()][:, :2] * 1000.0; und = lambda p: cv2.undistortPoints(np.asarray(p, np.float32).reshape(-1, 1, 2), Kg, Dg, P=Kg).reshape(-1, 2)
Hfp, _ = cv2.findHomography(obj, und(cc.reshape(-1, 2)), cv2.RANSAC, 2.0); Hpf = np.linalg.inv(Hfp)
C, Hlat = centers(np.load(ROOT / "reports/phase5_handeye/lattice_fija_px.npy")); to_pat = lambda px: (lambda w: w[:2] / w[2])(Hpf @ np.append(und(px)[0], 1.0))
print(f"fija: {len(cc)} esquinas del ChArUco; homografia OK | escala del patron en la fija: {np.sqrt(abs(np.linalg.det(Hfp[:2,:2]))):.3f} px/mm")
def red_tips(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); m = (((hsv[..., 0] < 5) | (hsv[..., 0] > 175)) & (hsv[..., 1] > 190) & (hsv[..., 2] > 100)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    ks = [k for k in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1 if st[k, cv2.CC_STAT_AREA] > 3000 and st[k, cv2.CC_STAT_TOP] <= 2][:2]           # los dedos entran por el borde superior
    if len(ks) < 2: return None, m
    tips = []
    for k in sorted(ks, key=lambda k: cen[k][0]):
        ys, xs = np.nonzero(lab == k); yb = ys.max(); sel = ys >= yb - 6; tips.append((float(xs[sel].mean()), float(yb - 3)))
    return np.array(tips), m
out = []
for it in a.items:
    parts = it.split(":"); sq, tilt, px, py = parts[:4]; arch = parts[4] if len(parts) > 4 else sq; tilt = float(tilt); patch = np.array([float(px), float(py)])
    img = cv2.imread(f"{a.dir}/{arch}.jpg"); pnp = H.pnp_charuco(img, Kw, Dw)
    if pnp is None: print(f"{sq}: NO detecto el ChArUco en la muneca"); continue
    tips, mask = red_tips(img)
    if tips is None: print(f"{sq}: no encuentro los dos dedos rojos"); continue
    rv, tv = np.array(pnp["rvec"]).reshape(3, 1), np.array(pnp["tvec"]).reshape(3, 1); R, _ = cv2.Rodrigues(rv); Cc = (-R.T @ tv).ravel()                       # camara en el marco del patron
    up = 1.0 if Cc[2] > 0 else -1.0; pts = []
    for u, v in tips:
        d = cv2.undistortPoints(np.array([[[u, v]]], np.float32), Kw, Dw).reshape(2); dp = R.T @ np.array([d[0], d[1], 1.0]); s = (up * a.h_tip - Cc[2]) / dp[2]; pts.append((Cc + s * dp)[:2])
    pts = np.array(pts); mid = pts.mean(0); sep = np.linalg.norm(pts[1] - pts[0])
    cen_px = np.array(C[(sq[0], int(sq[1]))]); cp = to_pat(cen_px); e_pat = mid - cp                                                                             # error de la punta en el marco del patron (mm)
    e_w = np.array([-e_pat[0], e_pat[1]])                                                                                                                              # patron +x = mundo -X ; patron +y = mundo +Y
    xy = np.array(json.load(open(ROOT / "reports/phase5_handeye/comp_destino_vs.json"))[sq]) if False else None
    f_, r_ = "abcdefgh".index(sq[0]), 8 - int(sq[1]); lat = lambda s_, t_: (lambda w: w[:2] / w[2])(Hlat @ np.array([s_, t_, 1.0]))
    cor_px = [lat(f_ - 1, r_ - 1), lat(f_, r_ - 1), lat(f_, r_), lat(f_ - 1, r_)]; cor_p = np.array([to_pat(c_) for c_ in cor_px])                     # 4 esquinas de la casilla (marco del patron, mm): sup-izq, sup-der, inf-der, inf-izq
    A, B = cor_p[0], cor_p[2]; Cc2, D2 = cor_p[1], cor_p[3]; M = np.array([B - A, -(D2 - Cc2)]).T; tt = np.linalg.solve(M, Cc2 - A); cen_diag = A + tt[0] * (B - A)                    # interseccion de las diagonales
    cen4 = 0.5 * cen_diag + 0.5 * cor_p.mean(0); wid = 0.5 * (np.linalg.norm(cor_p[1] - cor_p[0]) + np.linalg.norm(cor_p[2] - cor_p[3])); hei = 0.5 * (np.linalg.norm(cor_p[3] - cor_p[0]) + np.linalg.norm(cor_p[2] - cor_p[1]))
    from chess_board import Board; from so101_kin import load_config; bxy = np.array(Board(load_config(), "black").square_center(sq)[:2]) * 1000.0; rh_w = bxy / np.linalg.norm(bxy); rh_p = np.array([-rh_w[0], rh_w[1]])
    sh_mm = 15.0 * np.sin(np.radians(tilt)); tcp_p = mid - sh_mm * rh_p; e4_p = tcp_p - cen4; e4 = np.array([-e4_p[0], e4_p[1]])                                  # error del TCP (mundo) con el centro de las 4 esquinas y la inclinacion corregida en la direccion RADIAL de esta casilla
    print(f"{sq}: 4 esquinas (patron, mm) {np.round(cor_p,1).tolist()} | casilla medida {wid:.1f} x {hei:.1f} mm (prevista 33 x 28) | centro por diagonales {np.round(cen_diag,1)} vs media {np.round(cor_p.mean(0),1)}")
    print(f"{sq}: ERROR TCP-centro (mundo) eX={e4[0]:+.1f} eY={e4[1]:+.1f} mm  (|e|={np.hypot(*e4):.1f} mm) | desplazamiento punta->TCP por inclinacion {sh_mm:.1f} mm en la direccion radial ({rh_w[0]:+.2f},{rh_w[1]:+.2f})")
    ov = img.copy(); proj = lambda P3: cv2.projectPoints(np.asarray(P3, np.float64).reshape(-1, 1, 3), rv, tv, Kw, Dw)[0].reshape(-1, 2)
    q4 = proj(np.c_[cor_p, np.zeros(4)]); cv2.polylines(ov, [q4.astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), 3)
    for i0, i1 in ((0, 2), (1, 3)): cv2.line(ov, tuple(q4[i0].astype(int)), tuple(q4[i1].astype(int)), (255, 255, 0), 1)
    for nm_, p_ in enumerate(q4): cv2.putText(ov, str(nm_ + 1), tuple((p_ + 8).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    qc = proj([[cen4[0], cen4[1], 0]])[0]; qt = proj([[tcp_p[0], tcp_p[1], 0]])[0]; cv2.drawMarker(ov, tuple(qc.astype(int)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 44, 4); cv2.drawMarker(ov, tuple(qt.astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 44, 4)
    cv2.arrowedLine(ov, tuple(qt.astype(int)), tuple(qc.astype(int)), (0, 0, 255), 3, tipLength=0.25)
    for t_ in tips: cv2.drawMarker(ov, (int(t_[0]), int(t_[1])), (0, 255, 0), cv2.MARKER_CROSS, 26, 3)
    cv2.putText(ov, f"{sq}  amarillo=casilla (4 esquinas) | X cian=CENTRO | cruz magenta=TCP (suelo) | flecha roja = mover el TCP", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 4); cv2.putText(ov, f"{sq}  amarillo=casilla (4 esquinas) | X cian=CENTRO | cruz magenta=TCP (suelo) | flecha roja = mover el TCP", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    cv2.putText(ov, f"error TCP-centro: eX={e4[0]:+.1f} eY={e4[1]:+.1f} mm  |e|={np.hypot(*e4):.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3); cv2.imwrite(f"{a.dir}/{arch}_overlay.jpg", ov); print(f"{sq}: PX tcp_suelo={qt[0]:.0f},{qt[1]:.0f} centro={qc[0]:.0f},{qc[1]:.0f} esquinas={[[round(float(v)) for v in q] for q in q4]} puntas={[[round(t_[0]), round(t_[1])] for t_ in tips]}")
    out.append((sq, tilt, patch, e_w, pnp, sep, pts, mid, cp, tips))
    print(f"{sq}: ChArUco {pnp['n_corners']} ptos, reproy {pnp['reproj_px']:.2f} px | altura camara sobre el papel {abs(Cc[2]):.0f} mm | separacion de las puntas {sep:.1f} mm | punta-centro (mundo) dX={e_w[0]:+.1f} dY={e_w[1]:+.1f} mm [sin corregir la inclinacion]")
    o = img.copy(); [cv2.drawMarker(o, (int(t[0]), int(t[1])), (0, 255, 0), cv2.MARKER_CROSS, 30, 3) for t in tips]; cv2.imwrite(f"{a.dir}/{sq}_punta.jpg", o)
json.dump([dict(sq=s, tilt=t, patch=p.tolist(), err_mundo_sin_incl=e.tolist(), sep_mm=float(sp)) for s, t, p, e, _, sp, _, _, _, _ in out], open(f"{a.dir}/resultado.json", "w"), indent=1)
if __name__ == "__main__" and out:
    P = np.load(ROOT / "reports/phase5_handeye/lattice_fija_px.npy")
    # esquinas exteriores del tablero a partir de la rejilla 7x7 (extrapolando una casilla): en el marco del patron
    hull = {k: to_pat(np.array(v)) for k, v in dict(sup_izq=2 * P[0, 0] - P[1, 1], sup_der=2 * P[0, 6] - P[1, 5], inf_izq=2 * P[6, 0] - P[5, 1], inf_der=2 * P[6, 6] - P[5, 5]).items()}
    print("esquinas exteriores del tablero en el marco del patron (mm; patron mide 255 x 170):", {k: np.round(v, 1).tolist() for k, v in hull.items()})
    for sq, tilt, patch, e_w, pnp, sep, pts, mid, cp, tips in out: print(f"{sq}: centro casilla (patron) {np.round(cp,1)} | punta media (patron) {np.round(mid,1)} | puntas izq/der {np.round(pts[0],1)} {np.round(pts[1],1)}")
