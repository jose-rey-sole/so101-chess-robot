#!/usr/bin/env python3
"""Calibracion CINEMATICA con las capturas del ChArUco: ajusta los offsets de las 5 juntas (rad, sumados a q medido) junto con la pose del patron en la base y la extrinseca
camara->gripper, de modo que la FK coincida con lo que ve la camara. Restricciones: patron plano a z=10.3, prior debil de la extrinseca y de los offsets. Validacion cruzada
dejando una pose fuera. Luego comprueba, en las casillas donde el agarre sali centrado, si el TCP segun la FK nueva cae en el centro de la casilla.
  ./py.sh camera_calib/calib_cinematica.py"""
import sys, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from chess_board import Board
import handeye_capture as H
from calib_refinar import T, rod, lm
OUT = H.OUT; cfg = load_config(); kin = SO101Kin(cfg=cfg); geo = H.Geo(kin); tcp_g = kin.model.site("tcp").pos.copy() * 1000.0

def main():
    caps = [c for c in json.load(open(OUT / "calib_capturas.json")) if c.get("pnp")]; Q = [np.array(c["q"]) for c in caps]
    Tcp = [T(cv2.Rodrigues(np.array(c["pnp"]["rvec"]))[0], c["pnp"]["tvec"]) for c in caps]; r0 = np.load(OUT / "calib_refinada.npz"); Rn, tn = geo.nominal_cam2gripper()
    def pose_err(x, sel):
        T_pb, T_cg = T(rod(x[:3]), x[3:6]), T(rod(x[6:9]), x[9:12]); d = x[12:17]; out = []
        for i in sel:
            R, t = geo.gripper(Q[i] + d); Tbg = T_pb @ np.linalg.inv(Tcp[i]) @ np.linalg.inv(T_cg); dT = np.linalg.inv(T(R, t)) @ Tbg
            out += list(dT[:3, 3]) + list(cv2.Rodrigues(dT[:3, :3])[0].ravel() * 150.0)
        return np.array(out)
    def residuals(x, sel):
        T_pb = T(rod(x[:3]), x[3:6]); T_cg = T(rod(x[6:9]), x[9:12]); out = list(pose_err(x, sel))
        out += [(T_pb[2, 3] - 10.3) * 3.0, T_pb[0, 2] * 450, T_pb[1, 2] * 450]; out += list((T_cg[:3, 3] - tn) * 0.15); out += list(x[12:17] * 150.0 * 0.3)     # prior debil: offsets ~ 0
        return np.array(out)
    x0 = np.r_[cv2.Rodrigues(r0["T_pb"][:3, :3])[0].ravel(), r0["T_pb"][:3, 3], cv2.Rodrigues(r0["T_cg"][:3, :3])[0].ravel(), r0["T_cg"][:3, 3], np.zeros(5)]
    allsel = list(range(len(caps))); x, _ = lm(lambda v: residuals(v, allsel), x0)
    E0 = pose_err(np.r_[x[:12], np.zeros(5)], allsel).reshape(-1, 6)[:, :3]; E1 = pose_err(x, allsel).reshape(-1, 6)[:, :3]
    print(f"{len(caps)} poses | residuo de posicion del gripper (vision-FK): SIN offsets de juntas {np.linalg.norm(E0,axis=1).mean():.2f} mm (max {np.linalg.norm(E0,axis=1).max():.2f}) -> CON offsets {np.linalg.norm(E1,axis=1).mean():.2f} mm (max {np.linalg.norm(E1,axis=1).max():.2f})")
    names = ["pan", "lift", "elbow", "wflex", "roll"]; print("offsets de junta ajustados (grados):", {n: round(float(np.degrees(v)), 2) for n, v in zip(names, x[12:17])})
    loo = []
    for k in allsel:
        sel = [i for i in allsel if i != k]; xk, _ = lm(lambda v: residuals(v, sel), x); loo.append(np.linalg.norm(pose_err(xk, [k])[:3]))
    print(f"validacion cruzada (una pose fuera): error de posicion medio {np.mean(loo):.2f} mm, max {np.max(loo):.2f} mm")
    T_pb = T(rod(x[:3]), x[3:6]); ctr = T_pb[:3, 3] + T_pb[:3, 0] * (6 * 28.71 / 2) + T_pb[:3, 1] * (8 * 28.71 / 2); print(f"centro del patron en la base: ({ctr[0]:.1f}, {ctr[1]:.1f}) mm ; extrinseca t = {np.round(x[9:12],1)}")
    # --- comprobacion en las casillas con agarre bueno: TCP segun FK nueva frente al centro de la casilla (config actual)
    board = Board(cfg, "black"); mp = json.load(open(ROOT / "reports/phase5_handeye/comp_map.json")); tg = json.load(open(ROOT / "reports/phase5_handeye/comp_tangencial.json")); q0 = np.array([0, np.pi / 2, -np.pi / 2, 0, 0.0]); d = x[12:17]
    print("\ncasilla  centro(config)   TCP aplicado   | TCP segun FK nueva    | error frente al centro (nueva FK)   [antes: compensacion]")
    rows = [(s, v["tcp_abs"], "world", v["comp"]) for s, v in mp["points"].items()] + [(s, (np.array(v["center_mm"]) + np.array(v["comp_tangencial_mm"])).tolist(), "tang", v["comp_tangencial_mm"]) for s, v in tg.items()]
    for s, tabs, mode, comp in rows:
        c = np.array(board.square_center(s)[:2]) * 1000; p = np.array([tabs[0], tabs[1], 31.5]) / 1000; u = p[:2] / np.linalg.norm(p[:2])
        if mode == "tang": tl = 15.0 if s == "a4" else 5.0; t = np.radians(tl); z = np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)]); xd = np.array([-u[1], u[0], 0.0]); xd = xd if xd[0] >= 0 else -xd
        else: z = np.array([0, 0, -1.0]); xd = np.array([1.0, 0, 0])
        q, inf = kin.ik_multi(p, z, xd, q0=q0, tries=6, margin=0.05)
        if not inf["ok"]: print(f"{s}: sin IK"); continue
        R1, t1 = geo.gripper(q + d); R0, t0 = geo.gripper(q); tcp_new = (T(R1, t1) @ np.r_[tcp_g, 1])[:3]; tcp_old = (T(R0, t0) @ np.r_[tcp_g, 1])[:3]
        print(f"{s:4s}     ({c[0]:6.1f},{c[1]:6.1f})  ({tcp_old[0]:6.1f},{tcp_old[1]:6.1f})  | ({tcp_new[0]:6.1f},{tcp_new[1]:6.1f}) | ({tcp_new[0]-c[0]:+5.1f},{tcp_new[1]-c[1]:+5.1f})   [{comp[0]:+5.1f},{comp[1]:+5.1f}]")
    np.save(OUT / "offsets_juntas_rad.npy", d)

if __name__ == "__main__": main()
