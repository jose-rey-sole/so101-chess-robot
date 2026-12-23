"""ERROR DE LA PUNTA con el propio tablero por CRUCES del damero (variante de medir_punta_tablero.py robusta a la luz y a las sombras): en el canal b* (amarillo<->violeta) de la foto de muneca
busca los puntos de silla, los refina a subpixel, ajusta la rejilla 33x28 mm (homografia) y da el punto del tablero bajo el pixel c* (suelo bajo el TCP) respecto al centro de la casilla.
  ./py.sh camera_calib/medir_punta_esquinas.py CASILLA INCLINACION_deg FOTO.jpg [--out overlay.jpg]
Imprime tambien el pixel del centro de la casilla: la diferencia entre dos fotos de la MISMA pose mide el movimiento de la punta con resolucion de centesimas de mm."""
import sys, argparse, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
from localize_platform import load_intrinsics
from chess_board import Board; from so101_kin import load_config

SX, SY = 33.0, 28.0; P0 = np.array([520.0, 345.0]); SCALE = 8.2


def cruces(img):
    """puntos de silla subpixel del damero en la imagen sin distorsion."""
    b = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 2].astype(np.float32); g = cv2.GaussianBlur(b, (0, 0), 4)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=5); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=5); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=5)
    R = np.maximum(dxy ** 2 - dxx * dyy, 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h < 8) | (h > 174)) & (s > 190) & (v > 60); red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))      # abrir: las uniones del damero tambien pasan por tonos rojos, pero finos
    blk = cv2.morphologyEx(((v < 55)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    pads = cv2.dilate(red | blk, np.ones((21, 21), np.uint8)) > 0
    peak = (R == cv2.dilate(R, np.ones((61, 61), np.uint8))) & (R > 0.08 * np.percentile(R[~pads], 99.9)) & ~pads
    peak[:25] = peak[-25:] = False; peak[:, :25] = peak[:, -25:] = False
    ys, xs = np.nonzero(peak)
    if not len(xs): return np.empty((0, 2))
    P = np.c_[xs, ys].astype(np.float32).reshape(-1, 1, 2)
    Q = cv2.cornerSubPix(b, P.copy(), (13, 13), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.01))
    keep = []
    for p, q in zip(P.reshape(-1, 2), Q.reshape(-1, 2)):
        if np.linalg.norm(p - q) > 10: continue
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False); ring = np.c_[q[0] + 17 * np.cos(a), q[1] + 17 * np.sin(a)].astype(np.float32)      # prueba de damero: al rodear el cruce el color alterna 4 veces
        val = cv2.remap(g, ring[:, 0:1], ring[:, 1:2], cv2.INTER_LINEAR).ravel()
        if np.ptp(val) < 20: continue
        sg = val > (val.max() + val.min()) / 2
        if np.sum(sg != np.roll(sg, 1)) == 4 and np.all([np.linalg.norm(q - k) > 20 for k in keep]): keep.append(q)
    return np.array(keep, float).reshape(-1, 2)


def medir(sq, tilt, foto, out=None):
    K, D, _, _ = load_intrinsics("wrist"); img = cv2.undistort(cv2.imread(str(foto)), K, D); C = cruces(img)
    bxy = np.array(Board(load_config(), "black").square_center(sq)[:2]) * 1000.0; rh = bxy / np.linalg.norm(bxy); th = np.array([-rh[1], rh[0]])
    cstar = np.array([520.5, 345.6 - 2.4 * (tilt - 11.5)])                      # mismo c* que medir_punta_tablero.py (calibrado con ChArUco el 15-nov)
    if len(C) < 5: return dict(ok=False, motivo=f"solo {len(C)} cruces")
    # prior: rejilla con la orientacion radial de la casilla; luego homografia iterada
    A = SCALE * np.column_stack([th, rh]); pred = lambda w: P0 + (A.T @ w.T).T if False else P0 + np.c_[w @ th, w @ rh] * SCALE
    grid = np.array([(SX / 2 + SX * i, SY / 2 + SY * j) for i in range(-6, 6) for j in range(-6, 6)])
    f = pred; tol = 0.48; H = None
    for it in range(6):
        G = f(grid); src, dst = [], []
        for c in C:
            d = np.linalg.norm(G - c, axis=1); k = int(np.argmin(d))
            lim = tol * np.linalg.norm(f(grid[k:k + 1] + [SX, 0])[0] - G[k])
            if d[k] < lim: src.append(grid[k]); dst.append(c)
        if len(src) < 5: return dict(ok=False, motivo=f"solo {len(src)} cruces encajan en la rejilla")
        src, dst = np.array(src), np.array(dst); H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None: return dict(ok=False, motivo="sin homografia")
        f = (lambda H_: (lambda w: cv2.perspectiveTransform(np.asarray(w, float).reshape(-1, 1, 2), H_).reshape(-1, 2)))(H); tol = 0.3
    inl = inl.ravel() > 0; H = cv2.findHomography(src[inl], dst[inl], 0)[0]
    f = lambda w: cv2.perspectiveTransform(np.asarray(w, float).reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((f(src[inl]) - dst[inl]) ** 2, 1))))
    e = cv2.perspectiveTransform(cstar.reshape(1, 1, 2), np.linalg.inv(H)).reshape(2)
    esc = float(np.sqrt(abs(np.linalg.det(np.array([f([[1, 0]])[0] - f([[0, 0]])[0], f([[0, 1]])[0] - f([[0, 0]])[0]])))))
    # paridad de color: el centro de la casilla objetivo debe tener su color
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 2]; cen = f([[0, 0]])[0].astype(int); fi, ri = "abcdefgh".index(sq[0]), int(sq[1])
    oscura = (fi + ri - 1) % 2 == 0; patch = lab[max(cen[1] - 9, 0):cen[1] + 10, max(cen[0] - 9, 0):cen[0] + 10]
    amarillo = patch.size > 0 and float(np.median(patch)) > 140
    motivo = "ok"
    if not 7.0 <= esc <= 9.4: motivo = f"escala {esc:.1f} px/mm"
    elif amarillo == oscura: motivo = "paridad de color (rejilla desplazada)"
    elif inl.sum() < 6: motivo = f"{int(inl.sum())} cruces"
    elif rms > 2.5: motivo = f"residuo {rms:.1f} px"
    if out:
        o = img.copy()
        for p in C: cv2.circle(o, tuple(p.astype(int)), 9, (0, 255, 0), 2)
        for p in dst[inl]: cv2.circle(o, tuple(p.astype(int)), 3, (255, 255, 255), -1)
        cv2.polylines(o, [f([[16.5, 14], [-16.5, 14], [-16.5, -14], [16.5, -14]]).astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), 2)
        cv2.drawMarker(o, tuple(cstar.astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 40, 3)
        cv2.putText(o, f"error eX={e[0]:+.2f} eY={e[1]:+.2f} mm  n={int(inl.sum())} rms={rms:.2f}px {motivo}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2); cv2.imwrite(str(out), o)
    return dict(ok=motivo == "ok", motivo=motivo, ex=float(e[0]), ey=float(e[1]), n=int(inl.sum()), rms_px=rms, escala=esc, centro_px=f([[0, 0]])[0].tolist(), cstar_px=cstar.tolist(),
                H=H.tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("sq"); ap.add_argument("tilt", type=float); ap.add_argument("img"); ap.add_argument("--out"); a = ap.parse_args()
    r = medir(a.sq, a.tilt, a.img, a.out)
    if not r["ok"]: print(f"{a.sq}: NO MEDIBLE -> {r['motivo']}" + (f" (e={r['ex']:+.1f},{r['ey']:+.1f}, n={r['n']})" if "ex" in r else "")); sys.exit(2)
    print(f"{a.sq}: ERROR TCP-centro (mundo) eX={r['ex']:+.2f} eY={r['ey']:+.2f} mm | {r['n']} cruces, residuo {r['rms_px']:.2f} px, escala {r['escala']:.2f} px/mm | centro px ({r['centro_px'][0]:.1f}, {r['centro_px'][1]:.1f})")
