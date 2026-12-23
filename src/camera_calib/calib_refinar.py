#!/usr/bin/env python3
"""Refina la solucion de calibrateRobotWorldHandEye con RESTRICCIONES FISICAS: el patron esta plano sobre el tablero (z = 10.3 mm, cabeceo y alabeo ~0) y la extrinseca
camara->gripper tiene un prior debil. Parametros: pose del patron en la base (6) + extrinseca (6). Residuo por captura: pose del gripper segun la vision (patron + extrinseca) menos FK.
  ./py.sh camera_calib/calib_refinar.py"""
import sys, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
import handeye_capture as H
OUT = H.OUT
def T(R, t): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.asarray(t, float).ravel(); return M
def rod(v): return cv2.Rodrigues(np.asarray(v, float))[0]
def lm(fun, x0, iters=60, lam=1e-2):
    x = x0.copy(); r = fun(x); c = float(r @ r)
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            dx = np.zeros_like(x); dx[k] = 1e-6 if k % 6 < 3 else 1e-3; J[:, k] = (fun(x + dx) - r) / dx[k]
        A = J.T @ J; g = J.T @ r; ok = False
        for _ in range(10):
            st = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g); rn = fun(x + st); cn = float(rn @ rn)
            if cn < c: x, r, c, lam, ok = x + st, rn, cn, lam * 0.3, True; break
            lam *= 5
        if not ok or np.linalg.norm(st) < 1e-9: break
    return x, r

def main():
    caps = [c for c in json.load(open(OUT / "calib_capturas.json")) if c.get("pnp")]; kin = SO101Kin(cfg=load_config()); geo = H.Geo(kin); tcp_g = kin.model.site("tcp").pos.copy() * 1000.0
    Twg = []; Tcp = []
    for c in caps:
        R, t = geo.gripper(np.array(c["q"])); Twg.append(T(R, t)); r, _ = cv2.Rodrigues(np.array(c["pnp"]["rvec"])); Tcp.append(T(r, c["pnp"]["tvec"]))
    res0 = np.load(OUT / "calib_resultado.npz"); Tpb0, Tcg0 = res0["T_pb"], res0["T_cg"]                  # SHAH: patron->base, camara en el gripper
    Rn, tn = geo.nominal_cam2gripper()
    def unpack(x): return T(rod(x[:3]), x[3:6]), T(rod(x[6:9]), x[9:12])
    def residuals(x, prior=True):
        T_pb, T_cg = unpack(x); out = []
        for M, Tc in zip(Twg, Tcp):
            Tbg = T_pb @ np.linalg.inv(Tc) @ np.linalg.inv(T_cg) @ np.eye(4)            # T_cg es camara-en-gripper: gripper->base = patron->base * (camara<-patron)^-1 ... ver abajo
            Tbg = T_pb @ np.linalg.inv(Tc) @ np.linalg.inv(T_cg)                          # (gripper en base) = T_pb * C^-1 * T_gc con T_gc = inv(T_cg)
            dT = np.linalg.inv(M) @ Tbg; out += list(dT[:3, 3]); out += list(cv2.Rodrigues(dT[:3, :3])[0].ravel() * 150.0)    # 1 rad ~ 150 mm de brazo
        if prior:
            R_pb = T_pb[:3, :3]; zax = R_pb[:, 2]                                         # el eje z del patron debe ser vertical (plano horizontal)
            out += [(T_pb[2, 3] - 10.3) * 3.0, zax[0] * 150.0 * 3, zax[1] * 150.0 * 3]
            out += list((T_cg[:3, 3] - tn) * 0.15)                                       # prior debil de la extrinseca (~7 mm)
        return np.array(out)
    x0 = np.r_[cv2.Rodrigues(Tpb0[:3, :3])[0].ravel(), Tpb0[:3, 3], cv2.Rodrigues(Tcg0[:3, :3])[0].ravel(), Tcg0[:3, 3]]
    x, r = lm(residuals, x0); T_pb, T_cg = unpack(x)
    n = len(caps); R6 = residuals(x, prior=False).reshape(n, 6); pos = np.linalg.norm(R6[:, :3], axis=1)
    ctr = T_pb[:3, 3] + T_pb[:3, 0] * (6 * 28.71 / 2) + T_pb[:3, 1] * (8 * 28.71 / 2)
    ang = np.degrees(np.arccos(np.clip((np.trace(Rn.T @ T_cg[:3, :3]) - 1) / 2, -1, 1)))
    print(f"{n} capturas | residuo de posicion del gripper vision-FK: medio {pos.mean():.2f} mm, max {pos.max():.2f} mm")
    print(f"patron en la base: origen {np.round(T_pb[:3,3],1)} | eje x {np.round(T_pb[:3,0],3)} | eje y {np.round(T_pb[:3,1],3)} | z del patron {T_pb[2,3]:.1f} mm")
    print(f"centro del patron en la base: ({ctr[0]:.1f}, {ctr[1]:.1f}) mm  (el centro nominal del tablero es (0, 210))")
    print(f"extrinseca camara en el gripper: t = {np.round(T_cg[:3,3],1)} mm (prior {np.round(tn,1)}), giro vs prior {ang:.1f} deg")
    np.savez(OUT / "calib_refinada.npz", T_pb=T_pb, T_cg=T_cg, pos_res=pos, idx=[c["idx"] for c in caps])
    print("\nresiduo por pose (mm):", np.round(pos, 1))

if __name__ == "__main__": main()
