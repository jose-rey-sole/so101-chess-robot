#!/usr/bin/env python3
"""PLAN (solo simulacion, no toca el robot) de poses para la calibracion hand-eye de la camara de muneca.
  ./py.sh camera_calib/handeye_plan.py [--n 14] [--seed 0]
Con la extrinseca NOMINAL del MJCF (wrist_cam) busca configuraciones del brazo (5 juntas) desde las que la camara ve de lleno >=1 de los ArUco fijos del tablon
(ids 1,2,3; 25 mm), a 150-380 mm, con el TCP >= 60 mm sobre el tablon, dentro de limites; elige un subconjunto DIVERSO (marcador, distancia, inclinacion, roll) y
comprueba que la ruta articular entre poses consecutivas no baja de la altura segura. Guarda reports/phase5_handeye/poses_plan.json (q en rad del modelo)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, mujoco
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from localize_platform import load_intrinsics
from calibrate_zero_readonly import Contact
import handeye_capture as HC
MARK = {1: (147.5, 62.5), 2: (147.5, 357.5), 3: (-147.5, 357.5)}; HALF = 12.5; Z_MARK = 0.5   # mm
READY = np.array([0, np.pi / 2, -np.pi / 2, 0, 0.0])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=12); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--target", default="aruco", choices=["aruco", "charuco"]); ap.add_argument("--center", type=float, nargs=2, default=[0.0, 210.0]); a = ap.parse_args()
    cfg = load_config(); kin = SO101Kin(cfg=cfg); cp = Contact(kin); geo = HC.Geo(kin); XR, Xt = geo.nominal_cam2gripper(); m, d = kin.model, kin.data; cam = m.camera("wrist_cam").id
    K, D, (W, H), _ = load_intrinsics("wrist"); rng = np.random.default_rng(a.seed)
    def cam_pose(q):
        Rg, tg = geo.gripper(q); return Rg @ Xt + tg, Rg @ XR            # camara OpenCV (x der, y abajo, z delante) en el mundo, mm
    def view_charuco(q):
        # el pixel (640,540) (parte baja del encuadre, fuera de los pads) debe caer DENTRO del patron (180x240 mm, lado largo en Y, centrado en --center)
        c, R = cam_pose(q); ray = R @ np.linalg.solve(K, np.array([640.0, 540.0, 1.0]))
        if ray[2] >= -1e-6: return None
        hit = c + ray * ((11.0 - c[2]) / ray[2]); dist = float(np.linalg.norm(hit - c))
        if not (abs(hit[0] - a.center[0]) < 55 and abs(hit[1] - a.center[1]) < 85): return None
        n = R[:, 2]; ang = float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1))))
        return dist, ang, 100.0
    def view(q, mid):
        if a.target == "charuco": return view_charuco(q)
        c, R = cam_pose(q); cx, cy = MARK[mid]
        P = np.array([[cx + sx * HALF, cy + sy * HALF, Z_MARK] for sx in (-1, 1) for sy in (-1, 1)]); pc = (P - c) @ R   # coords OpenCV
        if np.any(pc[:, 2] < 100): return None
        u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]; v = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
        mg = 80
        if np.any((v < 360) & (u > 80) & (u < 920)): return None      # zona ocupada por los pads en la imagen
        if not (np.all(u > mg) and np.all(u < W - mg) and np.all(v > mg) and np.all(v < H - mg)): return None
        dist = float(np.linalg.norm(pc.mean(0)))
        n = R[:, 2]; ang = float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1))))      # inclinacion del eje optico respecto a la vertical
        return dist, ang, float(np.ptp(u))
    cands = []
    for _ in range(40000):
        q = np.array([rng.uniform(-0.9, 0.9), rng.uniform(0.55, 1.75), rng.uniform(-2.0, -0.95), rng.uniform(-0.3, 1.6), rng.uniform(-0.9, 0.9)])
        if np.any(q < kin.lo + 0.1) or np.any(q > kin.hi - 0.1): continue
        p, _ = kin.fk(q); p = p * 1000
        if p[2] < 80 or p[1] < 40: continue
        if cp(q)[2] < 30: continue          # punto mas bajo del gripper >= 30 mm sobre el plano del tablon (tablero a 10)
        for mid in (MARK if a.target == "aruco" else (0,)):
            r = view(q, mid)
            if r and 150 < r[0] < 380 and r[2] > 40 and r[1] < 55: cands.append((q, mid, r)); break
    print(f"configuraciones validas: {len(cands)}")
    if len(cands) < a.n: raise SystemExit("muy pocas: relajar restricciones")
    feat = lambda c: np.r_[c[0] * 1.0, c[2][0] / 200.0, c[2][1] / 30.0]
    chosen = [min(cands, key=lambda c: np.linalg.norm(c[0] - READY))]
    while len(chosen) < a.n:
        best = max(cands, key=lambda c: min(np.linalg.norm(feat(c) - feat(x)) + (0.8 if c[1] == x[1] else 0) * 0 for x in chosen)); chosen.append(best)
    # orden: vecino mas cercano en espacio articular desde ready
    order, cur = [], chosen[0]; rest = chosen[1:]; order.append(cur)
    while rest:
        k = min(range(len(rest)), key=lambda j: np.linalg.norm(rest[j][0] - cur[0])); nxt = rest.pop(k); order.append(nxt); cur = nxt
    zmin, prev = 1e9, READY
    for c in order:
        for t in np.linspace(0, 1, 30):
            zmin = min(zmin, cp(prev + t * (c[0] - prev))[2])
        prev = c[0]
    print(f"punto mas bajo del gripper en las rutas articulares ready->poses: {zmin:.0f} mm (tablero a 10 mm)")
    print("\n #  marcador  dist(mm)  incl.eje(deg)  q(deg) [pan lift elbow wflex roll]")
    for i, c in enumerate(order, 1): print(f"{i:2d}  id{c[1]}     {c[2][0]:6.0f}   {c[2][1]:6.1f}      {np.round(np.degrees(c[0]),0)}")
    out = ROOT / "reports/phase5_handeye"; out.mkdir(parents=True, exist_ok=True)
    json.dump([dict(q=c[0].tolist(), marker=c[1], dist_mm=c[2][0]) for c in order], open(out / "poses_plan.json", "w"), indent=1); print("\nguardado", out / "poses_plan.json")

if __name__ == "__main__": main()
