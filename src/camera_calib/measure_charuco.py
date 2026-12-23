#!/usr/bin/env python3
"""Mide el error de la punta (TCP) en una casilla con el ChArUco pegado en el tablero, de forma RELATIVA a una referencia donde se sabe que la punta cae bien (d4).
  ./py.sh camera_calib/measure_charuco.py d4 --shift 0 0 --save_ref        # referencia (patron centrado en d4)
  ./py.sh camera_calib/measure_charuco.py h8 --shift 25.5 38              # medida: compara con la referencia
--shift dx dy = (centro del patron) - (centro de la casilla), en mm del MUNDO (+X derecha desde la base, +Y hacia el tablero).
Metodo: PnP del ChArUco (tamano REAL en reports/phase5_handeye/charuco_tablero.json) -> punto objetivo (centro de casilla) en el marco del patron -> en el marco de la camara.
Con el TCP exactamente sobre el objetivo, a la misma altura y con la herramienta vertical, ese vector (camara->objetivo) es el mismo en cualquier casilla (la camara es solida
con el gripper). Su diferencia con la referencia, pasada al mundo con la FK (solo giros), es cuanto hay que MOVER el TCP. Solo lee encoders y camara: no mueve el robot."""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from mirror_raw_readonly import IDS, CAL, to_model
from localize_platform import load_intrinsics
import handeye_capture as H
OUT = H.OUT

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("square"); ap.add_argument("--shift", type=float, nargs=2, default=[0.0, 0.0]); ap.add_argument("--save_ref", action="store_true"); ap.add_argument("--from_meas", default=None, help="usar una medida ya guardada (--save_ref --ref FILE) en vez de la camara")
    ap.add_argument("--ref", default=str(OUT / "charuco_ref.json")); ap.add_argument("--image", default=None); ap.add_argument("--q_deg", type=float, nargs=5, default=None)
    ap.add_argument("--port", default="/dev/ttyACM0"); ap.add_argument("--save", default=None); a = ap.parse_args()
    cfg = load_config(); kin = SO101Kin(cfg=cfg); geo = H.Geo(kin); K, D, _, _ = load_intrinsics("wrist"); cal = json.loads(CAL.read_text())
    if a.from_meas:
        m = json.load(open(a.from_meas)); q = np.array(m["q"]); p_cam = np.array(m["p_cam_mm"]); img = None; pnp = None; target_p = None
    elif a.q_deg: q = np.radians(a.q_deg)
    else:
        from random_squares import Driver
        d = Driver(a.port)
        try: raws = [{n: d.r2(i, 56) for n, i in IDS.items()} for _ in range(5)]
        finally: d.close()
        raws = [r for r in raws if all(v is not None for v in r.values())]; q = np.mean([to_model({**{n: float(v) for n, v in r.items()}}, cfg, cal)[:5] for r in raws], 0)
    if not a.from_meas: img = cv2.imread(a.image) if a.image else H.grab_wrist()
    if a.save and img is not None: cv2.imwrite(a.save, img)
    if not a.from_meas: pnp = H.pnp_charuco(img, K, D)
    if not a.from_meas and pnp is None: raise SystemExit("no detecto el ChArUco con suficientes esquinas o la reproyeccion es mala (mira la imagen)")
    rj = json.load(open(OUT / "charuco_tablero.json")); sq = rj["square_m"] * 1000.0; W, Hh = rj.get("cols", 6) * sq, rj.get("rows", 8) * sq
    Rg, tg = geo.gripper(q); Rx, tx = geo.nominal_cam2gripper()
    if not a.from_meas:
        R_pc, _ = cv2.Rodrigues(np.array(pnp["rvec"])); t_pc = np.array(pnp["tvec"])
        Rg, tg = geo.gripper(q); Rx, tx = geo.nominal_cam2gripper(); Rc_w = Rg @ Rx
        R_pw = Rc_w @ R_pc                                            # patron -> mundo (segun FK + prior)
        best = None
        for k in range(4):                                            # patron cara arriba: x_p, y_p, z_p -> giro k*90 de (1,0,0),(0,-1,0),(0,0,-1)
            Rz = np.array([[np.cos(k * np.pi / 2), -np.sin(k * np.pi / 2), 0], [np.sin(k * np.pi / 2), np.cos(k * np.pi / 2), 0], [0, 0, 1.0]]); Rs = Rz @ np.diag([1, -1, -1.0])
            e = float(np.linalg.norm(R_pw - Rs))
            if best is None or e < best[0]: best = (e, k, Rs)
        e, k, Rs = best; ang = float(np.degrees(np.arccos(np.clip((np.trace(Rs.T @ R_pw) - 1) / 2, -1, 1))))
        long_axis = "Y" if abs(Rs[1, 1]) > 0.5 else "X"                 # eje del mundo al que queda paralelo el lado LARGO (eje y del patron)
        print(f"ChArUco: {pnp['n_corners']} esquinas, reproyeccion {pnp['reproj_px']:.2f} px | giro del patron en el mundo {k*90} deg (desajuste con FK {ang:.1f} deg) | lado largo paralelo a {long_axis}")
        center_p = np.array([W / 2, Hh / 2, 0.0]); target_p = center_p - Rs.T @ np.array([a.shift[0], a.shift[1], 0.0])
        p_cam = R_pc @ target_p + t_pc
        print(f"objetivo ({a.square}) visto desde la camara (mm): {np.round(p_cam, 1)} | distancia {np.linalg.norm(p_cam):.0f} mm")
    ref_file = Path(a.ref)
    if a.save_ref:
        json.dump(dict(square=a.square, p_cam_mm=p_cam.tolist(), q=q.tolist(), n_corners=pnp["n_corners"], reproj_px=pnp["reproj_px"]), open(ref_file, "w"), indent=1)
        print("REFERENCIA guardada en", ref_file, "(se asume que aqui la punta esta bien centrada)"); return
    ref_file = Path(a.ref) if not a.from_meas else Path(a.ref)
    if not ref_file.exists(): raise SystemExit("no hay referencia: primero --save_ref en d4")
    ref = json.load(open(ref_file)); dcam = p_cam - np.array(ref["p_cam_mm"])
    e_g = Rx @ dcam; e_w = Rg @ e_g                                # desplazamiento del objetivo respecto a la herramienta, en el mundo
    print(f"referencia: {ref['square']} (q {np.round(np.degrees(ref['q']),1)})")
    print(f"diferencia camara-objetivo vs referencia (mm, ejes camara): {np.round(dcam, 1)}")
    print(f"==> el objetivo esta desplazado de la punta (mundo, mm): dx={e_w[0]:+.1f}  dy={e_w[1]:+.1f}  dz={e_w[2]:+.1f}")
    print(f"    es decir: MOVER el TCP dx={e_w[0]:+.1f}, dy={e_w[1]:+.1f} mm (la compensacion de {a.square} seria la actual + ese vector)")
    if a.from_meas: return
    vis = img.copy(); import calibrate_intrinsics as ci; ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = rj["square_m"], rj["marker_m"], rj.get("cols", 6), rj.get("rows", 8); board = ci.make_board()
    cc, cid, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if cc is not None: cv2.aruco.drawDetectedCornersCharuco(vis, cc, cid)
    pt, _ = cv2.projectPoints(target_p.reshape(1, 3), np.array(pnp["rvec"]), t_pc, K, D); cv2.drawMarker(vis, tuple(int(v) for v in pt.ravel()), (255, 0, 255), cv2.MARKER_CROSS, 40, 3)
    o = OUT / f"charuco_{a.square}.jpg"; cv2.imwrite(str(o), vis); print("imagen anotada:", o)

if __name__ == "__main__": main()
