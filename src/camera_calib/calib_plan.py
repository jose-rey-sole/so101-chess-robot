#!/usr/bin/env python3
"""PLAN (solo simulacion, no toca el robot) de poses de HOVER para calibrar el tablero con la camara de muneca y el ChArUco pegado.
  ./py.sh camera_calib/calib_plan.py [--n 18] [--seed 0]
Genera poses con IK (cierre TANGENCIAL, inclinacion radial 0-20 deg), exige que la camara vea >= 12 de las 35 esquinas interiores del ChArUco (cuya posicion aproximada
se conoce: centrado en (0,210) mm, 8 casillas a lo largo de X y 6 a lo largo de Y), fuera de la zona de los pads, y elige un subconjunto DIVERSO que cubra todo el tablero.
Comprueba holgura sobre el tablero y limites en las rutas articulares desde ready. Guarda reports/phase5_handeye/calib_poses.json (q en rad del modelo)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from calibrate_zero_readonly import Contact
from localize_platform import load_intrinsics
import handeye_capture as HC
READY = np.array([0, np.pi / 2, -np.pi / 2, 0, 0.0]); SQ = 28.71
# esquinas interiores del ChArUco en el mundo (aprox.): 7 a lo largo de X (8 casillas) x 5 a lo largo de Y (6 casillas), a z = 10.3 mm
PAT = np.array([[(i - 3) * SQ, 210 + (j - 2) * SQ, 10.3] for i in range(7) for j in range(5)], float)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=18); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--min_corners", type=int, default=10); ap.add_argument("--dmin", type=float, default=120); ap.add_argument("--dmax", type=float, default=420); a = ap.parse_args()
    cfg = load_config(); kin = SO101Kin(cfg=cfg); cp = Contact(kin); geo = HC.Geo(kin); K, D, (W, H), _ = load_intrinsics("wrist"); Rx, tx = geo.nominal_cam2gripper()
    def visible(q):
        Rg, tg = geo.gripper(q); Rc = Rg @ Rx; tc = Rg @ tx + tg; pc = (PAT - tc) @ Rc
        if np.any(pc[:, 2] < 60): return 0, 0, 0
        u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]; v = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
        m = 60; ok = (u > m) & (u < W - m) & (v > m) & (v < H - m) & ~((v < 360) & (u > 80) & (u < 920))      # fuera de los bordes y de la zona de los pads
        dist = float(np.linalg.norm(pc[ok].mean(0))) if ok.any() else 0
        return int(ok.sum()), dist, float(np.degrees(np.arccos(np.clip(abs(Rc[2, 2]), 0, 1))))
    cands = []; q_seed = READY.copy(); nik = 0; ns = []
    for x in np.arange(-105, 106, 30):
        for y in np.arange(100, 331, 33):
            for z in (50, 62, 85, 110):
                for tl in (0, 10, 20, 30):
                    c = np.array([x, y]); r = np.hypot(*c); u_ = c / r; t = np.radians(tl); zd = np.array([u_[0] * np.sin(t), u_[1] * np.sin(t), -np.cos(t)])
                    q, inf = kin.ik_multi(np.array([x, y, z]) / 1000, zd, None, q0=q_seed, tries=4, margin=0.08)       # sin fijar el roll: se barre despues
                    if not inf["ok"]: continue
                    for roll in np.radians((-60, -30, 0, 30, 60)):
                        qq = q.copy(); qq[4] = roll
                        if cp(qq)[2] < 28: continue                        # punto mas bajo del gripper >= 18 mm sobre el tablero
                        nik += 1; n, dist, tilt = visible(qq); ns.append(n)
                        if n >= a.min_corners and a.dmin < dist < a.dmax: cands.append(dict(q=qq.tolist(), xyz=[float(x), float(y), float(z)], tilt=tl, roll=float(np.degrees(roll)), n=n, dist=dist))
    print("poses con IK valida:", nik, "| esquinas visibles (percentiles 50/90/max):", np.percentile(ns, [50, 90]).round(0), max(ns) if ns else 0, "| candidatas validas:", len(cands))
    if len(cands) < a.n: raise SystemExit("muy pocas: relajar restricciones")
    feat = lambda c: np.array([c["xyz"][0] / 70, c["xyz"][1] / 70, c["xyz"][2] / 60, c["tilt"] / 15, c["roll"] / 40])
    chosen = [min(cands, key=lambda c: np.linalg.norm(np.array(c["q"]) - READY))]
    while len(chosen) < a.n: chosen.append(max(cands, key=lambda c: min(np.linalg.norm(feat(c) - feat(x)) for x in chosen)))
    order, rest, cur = [chosen[0]], chosen[1:], chosen[0]
    while rest:
        k = min(range(len(rest)), key=lambda j: np.linalg.norm(np.array(rest[j]["q"]) - np.array(cur["q"]))); cur = rest.pop(k); order.append(cur)
    route = [READY] + [np.array(c["q"]) for c in order] + [READY]; zmin = 1e9; lim_ok = True
    for q0, q1 in zip(route[:-1], route[1:]):
        for t in np.linspace(0, 1, 40): q = q0 + t * (q1 - q0); zmin = min(zmin, cp(q)[2]); lim_ok &= bool(np.all(q > kin.lo + 0.03) and np.all(q < kin.hi - 0.03))
    Tt = sum(max(2.5, float(np.max(np.abs(q1 - q0))) / 0.35 * 1.875) for q0, q1 in zip(route[:-1], route[1:]))
    print(f"ruta ready -> {len(order)} poses -> ready: punto mas bajo del gripper {zmin:.0f} mm (tablero 10), limites {lim_ok}, duracion ~{Tt:.0f} s + pausas")
    print("\n #   TCP x     y     z   incl  roll  esquinas  dist.cam   q(deg) [pan lift elbow wflex roll]")
    for i, c in enumerate(order, 1): print(f"{i:2d}  {c['xyz'][0]:6.0f} {c['xyz'][1]:6.0f} {c['xyz'][2]:4.0f}  {c['tilt']:3d}  {c['roll']:5.0f}   {c['n']:3d}     {c['dist']:5.0f}   {np.round(np.degrees(c['q']),0)}")
    out = ROOT / "reports/phase5_handeye"; json.dump(order, open(out / "calib_poses.json", "w"), indent=1); print("\nguardado", out / "calib_poses.json")

if __name__ == "__main__": main()
