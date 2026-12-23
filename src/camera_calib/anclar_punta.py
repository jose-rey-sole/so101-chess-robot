#!/usr/bin/env python3
"""ANCLA el desfase entre 'la punta roja de los pads' y el centro real de agarre: foto de muneca antes de cerrar con un peon BLANCO/cian de pie entre los pads abiertos y el ChArUco debajo.
Mide el centro de la BASE del peon (circulo de 13 mm de radio ajustado a su contorno proyectado al plano del papel) y el punto medio de las puntas de los pads, ambos en el marco del patron (mm).
  ./py.sh camera_calib/anclar_punta.py reports/calib_punta/d4_peon.jpg --tilt 11 [--h_tip 9.6]"""
import sys, json, argparse
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
import handeye_capture as H
from localize_platform import load_intrinsics
ap = argparse.ArgumentParser(); ap.add_argument("img"); ap.add_argument("--tilt", type=float, default=11.0); ap.add_argument("--h_tip", type=float, default=9.6); ap.add_argument("--r_base", type=float, default=13.05); ap.add_argument("--z_base", type=float, default=2.0); ap.add_argument("--out", default=None); a = ap.parse_args()
Kw, Dw, _, _ = load_intrinsics("wrist"); img = cv2.imread(a.img); pnp = H.pnp_charuco(img, Kw, Dw); assert pnp, "no detecto el ChArUco"
R, _ = cv2.Rodrigues(np.array(pnp["rvec"]).reshape(3, 1)); tv = np.array(pnp["tvec"]).reshape(3, 1); Cc = (-R.T @ tv).ravel(); up = 1.0 if Cc[2] > 0 else -1.0
def a_plano(pts_px, h):
    out = []
    for u, v in np.asarray(pts_px, float).reshape(-1, 2):
        d = cv2.undistortPoints(np.array([[[u, v]]], np.float32), Kw, Dw).reshape(2); dp = R.T @ np.array([d[0], d[1], 1.0]); s = (up * h - Cc[2]) / dp[2]; out.append((Cc + s * dp)[:2])
    return np.array(out)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); Hh, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
red = (((Hh < 5) | (Hh > 175)) & (S > 190) & (V > 100)).astype(np.uint8); red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); n, lab, st, cen = cv2.connectedComponentsWithStats(red)
ks = sorted([k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > 3000 and st[k, cv2.CC_STAT_TOP] <= 2], key=lambda k: -st[k, cv2.CC_STAT_AREA])[:2]; assert len(ks) == 2, "no veo los dos dedos"
tips = []
for k in sorted(ks, key=lambda k: cen[k][0]): ys, xs = np.nonzero(lab == k); yb = ys.max(); sel = ys >= yb - 6; tips.append((float(xs[sel].mean()), float(yb - 3)))
tipp = a_plano(tips, a.h_tip); mid = tipp.mean(0)
m = (((Hh < 16) | (Hh > 176)) & (S > 22) & (S < 85) & (V > 215)).astype(np.uint8) * 255; m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8)), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); mk = (lab == k).astype(np.uint8)
w = mk.sum(1).astype(float); ys = np.nonzero(w > 0)[0]; y0, y1 = ys.min(), ys.max(); ws = cv2.GaussianBlur(w.reshape(-1, 1), (1, 31), 0).ravel(); mid_rows = np.arange(int(y0 + 0.30 * (y1 - y0)), int(y0 + 0.75 * (y1 - y0))); yw = int(mid_rows[np.argmin(ws[mid_rows])])  # cintura entre cabeza y base
cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float); cb = c[c[:, 1] >= yw + 0.25 * (y1 - yw)]      # contorno de la base, sin la zona de la cintura
P = a_plano(cb, a.z_base); cen_p = P.mean(0)
for _ in range(60):                                                                                         # centro de un circulo de radio fijo: minimiza (|p-c|-r)^2
    d = P - cen_p; dist = np.linalg.norm(d, axis=1); g = (d / dist[:, None] * (dist - a.r_base)[:, None]).mean(0); cen_p = cen_p + 0.8 * g
res = np.abs(np.linalg.norm(P - cen_p, axis=1) - a.r_base).mean()
print(f"ChArUco {pnp['n_corners']} ptos, reproy {pnp['reproj_px']:.2f} px | cintura en y={yw}px, contorno base {len(cb)} ptos, residuo del circulo {res:.2f} mm")
print(f"puntas (patron, mm): izq {np.round(tipp[0],1)} der {np.round(tipp[1],1)} | punto medio {np.round(mid,1)} | separacion {np.linalg.norm(tipp[1]-tipp[0]):.1f} mm")
print(f"centro de la base del peon (patron, mm): {np.round(cen_p,1)}")
dp = cen_p - mid; dX, dY = -dp[0], dp[1]                                                                    # patron +x = mundo -X ; patron +y = mundo +Y
print(f"peon - punto medio de las puntas (mundo): dX={dX:+.1f} mm, dY={dY:+.1f} mm   (dY>0: el peon queda MAS LEJOS del robot que las puntas)")
sh = 15.0 * np.sin(np.radians(a.tilt)); print(f"con la inclinacion ({a.tilt:g} deg) el TCP (centro del pad, 15 mm sobre la punta) esta {sh:.1f} mm mas cerca del robot que la punta -> peon - TCP: dX={dX:+.1f}, dY={dY + sh:+.1f} mm")
o = img.copy(); [cv2.drawMarker(o, (int(t[0]), int(t[1])), (0, 255, 0), cv2.MARKER_CROSS, 30, 3) for t in tips]; cv2.polylines(o, [cb.astype(np.int32).reshape(-1, 1, 2)], False, (255, 0, 255), 3)
if a.out: cv2.imwrite(a.out, o)
