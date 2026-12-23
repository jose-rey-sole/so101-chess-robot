#!/usr/bin/env python3
"""SOLO LECTURA: lee los encoders del brazo (torque apagado o no), calcula la pose del TCP por cinematica directa (inclinacion, altura) y la casilla mas cercana. Uso: ./py.sh control/leer_pose_actual.py"""
import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from mirror_raw_readonly import IDS, CAL, to_model
from random_squares import Driver
import pick_place_real as P
cfg = load_config(); kin = SO101Kin(cfg=cfg); cal = json.loads(CAL.read_text()); d = Driver("/dev/ttyACM0")
try: raws = [{n: d.r2(i, 56) for n, i in IDS.items()} for _ in range(5)]
finally: d.close()
raws = [r for r in raws if all(v is not None for v in r.values())]; q = np.mean([to_model({**{n: float(v) for n, v in r.items()}}, cfg, cal)[:5] for r in raws], 0)
print("raw medio:", {n: round(float(np.mean([r[n] for r in raws])), 1) for n in IDS}); print("q (deg):", np.round(np.degrees(q), 1))
import inspect
fk = [m for m in dir(kin) if "fk" in m.lower() or "forward" in m.lower() or "tcp" in m.lower() or "pose" in m.lower()]; print("metodos fk:", fk)
p, R = kin.fk(q)[:2] if isinstance(kin.fk(q), tuple) else (kin.fk(q)[:3, 3], kin.fk(q)[:3, :3])
p = np.asarray(p).ravel() * 1000; zt = R[:, 2]; tilt = np.degrees(np.arccos(np.clip(-zt[2], -1, 1))); print(f"TCP del modelo (mm): x={p[0]:.1f} y={p[1]:.1f} z={p[2]:.1f} | eje de la herramienta {np.round(zt,2)} | inclinacion respecto a la vertical {tilt:.1f} deg | radio {np.hypot(p[0], p[1]):.1f} mm")
b = P.Board(cfg, "black"); allsq = [f"{f}{r}" for f in "abcdefgh" for r in range(1, 9)]; pj = json.load(open(ROOT / "reports/phase5_handeye/comp_destino_vs.json"))
d_ = sorted((np.hypot(*(np.array(b.square_center(n)[:2]) * 1000 + np.array(pj[n]) - p[:2])), n) for n in allsq)[:3]; print("casillas mas cercanas al TCP+compensacion (distancia mm):", [(n, round(float(v), 1)) for v, n in d_])
