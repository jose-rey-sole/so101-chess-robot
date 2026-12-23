#!/usr/bin/env python3
"""Resuelve la calibracion con las capturas de calib_capturas.json (poses del brazo + pose del patron ChArUco vista por la camara de muneca):
  cv2.calibrateRobotWorldHandEye  ->  pose del PATRON en el marco del robot (base) y extrinseca gripper->camara.
Despues compara, pose a pose, la posicion del TCP segun la FK con la posicion del TCP segun la VISION (pose del patron + extrinseca): el residuo es el error
cinematico en esa pose (parte constante absorbida por la extrinseca).   ./py.sh camera_calib/calib_resolver.py [capturas.json]"""
import sys, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
import handeye_capture as H
OUT = H.OUT

def T(R, t): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.asarray(t, float).ravel(); return M
def main():
    caps = [c for c in json.load(open(OUT / (sys.argv[1] if len(sys.argv) > 1 else "calib_capturas.json"))) if c.get("pnp")]; print(f"{len(caps)} capturas validas")
    kin = SO101Kin(cfg=load_config()); geo = H.Geo(kin); tcp_g = kin.model.site("tcp").pos.copy() * 1000.0
    Twg, Tcp = [], []
    for c in caps:
        R, t = geo.gripper(np.array(c["q"])); Twg.append(T(R, t)); r, _ = cv2.Rodrigues(np.array(c["pnp"]["rvec"])); Tcp.append(T(r, c["pnp"]["tvec"]))
    Rb2g = [np.linalg.inv(M)[:3, :3] for M in Twg]; tb2g = [np.linalg.inv(M)[:3, 3].reshape(3, 1) for M in Twg]; Rw2c = [M[:3, :3] for M in Tcp]; tw2c = [M[:3, 3].reshape(3, 1) for M in Tcp]
    Rn, tn = geo.nominal_cam2gripper(); res = {}
    for name, meth in (("SHAH", cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH), ("LI", cv2.CALIB_ROBOT_WORLD_HAND_EYE_LI)):
        Rbw, tbw, Rgc, tgc = cv2.calibrateRobotWorldHandEye(Rw2c, tw2c, Rb2g, tb2g, method=meth)
        T_bp = T(Rbw, tbw)                     # base -> patron (pose del patron expresada en la base: lleva coordenadas de la base a las del patron)
        T_gc = T(Rgc, tgc)                     # gripper -> camara
        T_pb = np.linalg.inv(T_bp); T_cg = np.linalg.inv(T_gc)            # T_gc = 'gripper2cam' de OpenCV (x_cam = T_gc x_gripper); T_cg = pose de la camara en el gripper
        errs = []
        for M, Tc in zip(Twg, Tcp):
            Tbg_vis = T_pb @ np.linalg.inv(Tc) @ T_gc                       # pose del gripper en la base segun la vision: W^-1 C^-1 G
            errs.append((Tbg_vis @ np.r_[tcp_g, 1])[:3] - (M @ np.r_[tcp_g, 1])[:3])
        E = np.array(errs); res[name] = dict(T_pb=T_pb, T_cg=T_cg, E=E)
        Xc = np.linalg.inv(T_gc)               # camara -> gripper... (extrinseca cam en el gripper = T_gripper<-cam)
        t_cam_in_g = T_cg[:3, 3]; Rcg = T_cg[:3, :3]                         # camara expresada en el marco del gripper
        ang = np.degrees(np.arccos(np.clip((np.trace(Rn.T @ Rcg) - 1) / 2, -1, 1)))
        print(f"\n[{name}] extrinseca camara en el gripper: t = {np.round(t_cam_in_g,1)} mm (prior {np.round(tn,1)}), giro vs prior {ang:.1f} deg")
        print(f"[{name}] patron en la base: origen {np.round(T_pb[:3,3],1)} mm | eje x {np.round(T_pb[:3,0],3)} | eje y {np.round(T_pb[:3,1],3)}")
        print(f"[{name}] residuo FK vs vision del TCP (mm): medio {np.linalg.norm(E - E.mean(0), axis=1).mean():.2f}, max {np.linalg.norm(E - E.mean(0), axis=1).max():.2f} | sesgo medio {np.round(E.mean(0),2)} | RMS por eje {np.round(E.std(0),2)}")
    best = res["SHAH"]; E = best["E"]
    print("\n pose  TCP FK (x,y,z)             error TCP vision-FK (dx,dy,dz) tras quitar el sesgo")
    for c, M, e in zip(caps, Twg, E):
        tcp = (M @ np.r_[tcp_g, 1])[:3]; d = e - E.mean(0); print(f"  {c['idx']:2d}   {np.round(tcp,0)}   {np.round(d,2)}  |{np.linalg.norm(d):.2f}|")
    np.savez(OUT / "calib_resultado.npz", T_pb=best["T_pb"], T_cg=best["T_cg"], E=E, idx=[c["idx"] for c in caps])

if __name__ == "__main__": main()
