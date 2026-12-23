#!/usr/bin/env python3
"""EJECUTOR + SOLVER de la calibracion hand-eye de la camara de muneca (cabeza de pose: reports/phase5_handeye/poses_plan.json de handeye_plan.py).
  ./py.sh camera_calib/handeye_capture.py                 # SIMULACION: valida limites, velocidad y holgura sobre el tablero. NO toca el robot
  ./py.sh camera_calib/handeye_capture.py --go            # ejecuta: pose a pose, se asienta, lee encoders y captura; pide Enter entre poses con --step
  ./py.sh camera_calib/handeye_capture.py --solve         # solo resuelve con las capturas ya guardadas (sin robot)
Por pose: 5 lecturas de encoders (FK del gripper en el mundo) + foto de la camara de muneca -> ArUco ids 1-3 del tablon (mundo conocido) -> PnP (K,D) ->
cv2.calibrateHandEye (camara->gripper). Comprobacion objetiva: con la X resuelta, cada pose estima la posicion MUNDO de cada marcador; el residuo (mm) frente
a su posicion conocida mide la calidad (incluye el error de la cinematica directa). Compara con la extrinseca nominal del MJCF. Guarda handeye.json.
Seguridad: arranque a <=25 deg de ready; torque 400; guardas confirmadas de corriente (>600 mA) y temperatura (>55 C); al abortar -> objetivo = posicion actual."""
import argparse, json, sys, time, itertools
from pathlib import Path
import numpy as np, cv2, mujoco
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from mirror_raw_readonly import IDS, ARM, CAL, to_model
from random_squares import Driver, q_to_raw
from calibrate_zero_readonly import Contact
from localize_platform import load_intrinsics
from board_pose import detect_markers, MARKERS, MARKER_HALF
import cameras
OUT = ROOT / "reports/phase5_handeye"; READY = np.array([0, np.pi / 2, -np.pi / 2, 0, 0.0]); Z_MARK = 0.5
MUJ2CV = np.diag([1.0, -1.0, -1.0])

def minjerk(s): return 10 * s**3 - 15 * s**4 + 6 * s**5

def _fetch(name, n=1, gap=0.06):
    """fotograma(s) del servidor de camaras (si esta corriendo); None si no esta"""
    import urllib.request, time
    try:
        fr = []
        for _ in range(n):
            b = urllib.request.urlopen(f"http://127.0.0.1:8766/{name}_raw.jpg", timeout=2).read(); fr.append(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)); time.sleep(gap)
        return np.mean([f.astype(np.float32) for f in fr], axis=0).astype(np.uint8) if n > 1 else fr[0]
    except Exception: return None

def grab_wrist(n=6):
    im = _fetch("wrist", 4)
    if im is not None: return im
    cap = cv2.VideoCapture(cameras.WRIST_DEV, cv2.CAP_V4L2); cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(20): cap.grab()
    fr = [f for ok, f in (cap.read() for _ in range(n)) if ok]; cap.release()
    if not fr: raise RuntimeError("sin imagen de la camara de muneca (puede estar ocupada por el visor: cierra live_view.py)")
    return np.mean([f.astype(np.float32) for f in fr], axis=0).astype(np.uint8)

class Geo:
    """FK del cuerpo gripper (mm, mundo) y camara nominal del MJCF."""
    def __init__(self, kin):
        self.k, m = kin, kin.model; self.b = m.body("gripper").id; self.c = m.camera("wrist_cam").id
    def gripper(self, q):
        self.k._set(q); d = self.k.data; return d.xmat[self.b].reshape(3, 3).copy(), d.xpos[self.b].copy() * 1000
    def nominal_cam2gripper(self):
        pf = OUT / "prior_extrinsic.json"
        if pf.exists(): j = json.load(open(pf)); return np.array(j["R"]), np.array(j["t_mm"])      # estimacion burda previa (mejor que el MJCF)
        q = READY; Rg, tg = self.gripper(q); d = self.k.data; mujoco.mj_camlight(self.k.model, d)
        Rc = d.cam_xmat[self.c].reshape(3, 3) @ MUJ2CV; tc = d.cam_xpos[self.c] * 1000
        return Rg.T @ Rc, Rg.T @ (tc - tg)          # R,t de la camara (OpenCV) en el marco del gripper

def marker_world(mid):
    cx, cy = MARKERS[mid]; return np.array([[cx + sx * MARKER_HALF, cy + sy * MARKER_HALF, Z_MARK] for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))], np.float64)  # mundo +X der, +Y hacia tablero: orden ArUco TL,TR,BR,BL si se mira desde arriba con +Y arriba

def pnp_charuco(img, K, D, min_markers=3, max_err=3.0):
    """pose tablero ChArUco (marco del propio patron, mm) -> camara, con las esquinas de los MARCADORES detectados (mas robusto que pedir esquinas interiores):
    id -> esquinas del tablero, PnP coplanar (IPPE + RANSAC) y refinado iterativo. No necesita conocer donde esta el patron en el mundo, solo que este QUIETO."""
    import calibrate_intrinsics as ci
    rf = OUT / "charuco_tablero.json"
    if rf.exists(): j = json.load(open(rf)); ci.SQUARE_M, ci.MARKER_M, ci.COLS, ci.ROWS = j["square_m"], j["marker_m"], j.get("cols", 6), j.get("rows", 8)
    board = ci.make_board(); allids = board.getIds().ravel().tolist(); objs = board.getObjPoints(); d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); best = None
    for g in (g0, cv2.createCLAHE(3.0, (8, 8)).apply(g0), (255 * (g0 / 255.0) ** 1.6).astype(np.uint8)):
        p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; p.adaptiveThreshWinSizeMax = 53; p.minMarkerPerimeterRate = 0.02
        c, ids, _ = cv2.aruco.ArucoDetector(d, p).detectMarkers(g)
        if ids is None or len(ids) < min_markers: continue
        P = np.vstack([np.array(objs[allids.index(int(i))]).reshape(4, 3) * 1000.0 for i in ids.ravel() if int(i) in allids]); Q = np.vstack([q.reshape(4, 2) for i, q in zip(ids.ravel(), c) if int(i) in allids])
        if len(P) < 4 * min_markers: continue
        ok, rv, tv, inl = cv2.solvePnPRansac(P, Q, K, D, flags=cv2.SOLVEPNP_IPPE, reprojectionError=4.0, iterationsCount=200)
        if not ok or inl is None or len(inl) < 8: continue
        rv, tv = cv2.solvePnPRefineLM(P[inl.ravel()], Q[inl.ravel()], K, D, rv, tv)
        err = float(np.linalg.norm(cv2.projectPoints(P[inl.ravel()], rv, tv, K, D)[0].reshape(-1, 2) - Q[inl.ravel()], axis=1).mean())
        if err <= max_err and (best is None or (len(inl), -err) > (best[0], -best[3])): best = (len(inl), rv, tv, err)
    if best is None: return None
    return dict(rvec=best[1].ravel().tolist(), tvec=best[2].ravel().tolist(), ids=[0], n_corners=int(best[0]), reproj_px=best[3], target="charuco")

def pnp_from_frame(img, K, D, Rg, tg, X_nom):
    """pose target(mundo)->camara. Asigna las esquinas de cada marcador probando las 8 permutaciones (4 giros x 2 sentidos) y eligiendo la mas cercana a la
    prediccion con FK + extrinseca nominal; luego PnP iterativo con todos los marcadores."""
    found = {i: q for i, q in detect_markers(img).items() if i in (1, 2, 3)}
    if not found: return None
    Rc = Rg @ X_nom[0]; tc = Rg @ X_nom[1] + tg; Rw2c = Rc.T; tw2c = -Rc.T @ tc     # prediccion mundo->camara
    rv0, _ = cv2.Rodrigues(Rw2c); P, Q = [], []; ids = []
    for i, c in found.items():
        W = marker_world(i); pred, _ = cv2.projectPoints(W, rv0, tw2c.reshape(3, 1), K, D); pred = pred.reshape(-1, 2); best = None
        for rev in (False, True):
            cc = c[::-1] if rev else c
            for sh in range(4):
                e = float(np.linalg.norm(np.roll(cc, sh, 0) - pred, axis=1).mean())
                if best is None or e < best[0]: best = (e, np.roll(cc, sh, 0))
        if best[0] > 250: continue          # incompatible con la prediccion: descartar el marcador
        P.append(W); Q.append(best[1]); ids.append(i)
    if not P: return None
    P, Q = np.vstack(P), np.vstack(Q)
    ok, rv, tv = cv2.solvePnP(P, Q, K, D, rvec=rv0.copy(), tvec=tw2c.reshape(3, 1).copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: return None
    err = float(np.linalg.norm(cv2.projectPoints(P, rv, tv, K, D)[0].reshape(-1, 2) - Q, axis=1).mean())
    return dict(rvec=rv.ravel().tolist(), tvec=tv.ravel().tolist(), ids=ids, reproj_px=err)

def solve(caps, geo):
    Rg, tg, Rt, tt = [], [], [], []
    for c in caps:
        R, t = geo.gripper(np.array(c["q"])); Rg.append(R); tg.append(t.reshape(3, 1))
        r, _ = cv2.Rodrigues(np.array(c["pnp"]["rvec"])); Rt.append(r); tt.append(np.array(c["pnp"]["tvec"]).reshape(3, 1))
    Rn, tn = geo.nominal_cam2gripper(); res = {}
    for name, meth in (("TSAI", cv2.CALIB_HAND_EYE_TSAI), ("PARK", cv2.CALIB_HAND_EYE_PARK), ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS)):
        Rx, tx = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=meth); Rx = np.asarray(Rx); tx = np.asarray(tx).ravel()
        # residuo objetivo: posicion MUNDO estimada de cada marcador vs conocida
        errs = []
        if caps and caps[0]["pnp"].get("target") == "charuco":
            # objetivo quieto: la pose del tablero en el MUNDO debe ser la misma en todas las poses (dispersion = calidad)
            Ts = []
            for c, R, t in zip(caps, Rg, tg):
                Rc = R @ Rx; tc = R @ tx.reshape(3, 1) + t; r, _ = cv2.Rodrigues(np.array(c["pnp"]["rvec"])); tv = np.array(c["pnp"]["tvec"]).reshape(3, 1)
                Ts.append((Rc @ r, (Rc @ tv + tc).ravel()))
            P = np.array([T[1] for T in Ts]); m = P.mean(0); errs = list(np.linalg.norm(P - m, axis=1))
            Rm0 = Ts[0][0]; rot = [float(np.degrees(np.arccos(np.clip((np.trace(Rm0.T @ T[0]) - 1) / 2, -1, 1)))) for T in Ts]
            res_extra = dict(rot_spread_deg_max=float(max(rot)))
        for c, R, t in ([] if errs else zip(caps, Rg, tg)):
            Rc = R @ Rx; tc = R @ tx.reshape(3, 1) + t; r, _ = cv2.Rodrigues(np.array(c["pnp"]["rvec"])); tv = np.array(c["pnp"]["tvec"]).reshape(3, 1)
            for mid in c["pnp"]["ids"]:
                pc = r @ marker_world(mid).mean(0).reshape(3, 1) + tv           # centro del marcador en camara (segun PnP)
                pw = Rc @ pc + tc; errs.append(float(np.linalg.norm(pw.ravel() - np.array([*MARKERS[mid], Z_MARK]))))
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rn.T @ Rx) - 1) / 2, -1, 1))))
        res[name] = dict(**(res_extra if errs and 'res_extra' in dir() else {}), R=Rx.tolist(), t_mm=tx.tolist(), resid_mm_mean=float(np.mean(errs)), resid_mm_max=float(np.max(errs)), dt_vs_nominal_mm=(tx - tn).tolist(), drot_vs_nominal_deg=ang)
    return res, tn

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--go", action="store_true"); ap.add_argument("--solve", action="store_true"); ap.add_argument("--step", action="store_true")
    ap.add_argument("--plan", default=str(OUT / "poses_plan.json")); ap.add_argument("--target", default="aruco", choices=["aruco", "charuco"]); ap.add_argument("--only", type=int, nargs="+", default=None, help="solo estas poses (numeracion del plan, desde 1)"); ap.add_argument("--append", action="store_true", help="anade a capturas.json en vez de empezar de cero"); ap.add_argument("--caps", default="capturas.json"); ap.add_argument("--speed", type=float, default=0.4, help="rad/s maximo por junta")
    ap.add_argument("--torque", type=int, default=400); ap.add_argument("--max_current_mA", type=float, default=600); ap.add_argument("--max_temp", type=int, default=55)
    ap.add_argument("--max_step_rad", type=float, default=0.04); ap.add_argument("--hz", type=float, default=30); ap.add_argument("--port", default="/dev/ttyACM0")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(); kin = SO101Kin(cfg=cfg); cp = Contact(kin); geo = Geo(kin); K, D, _, _ = load_intrinsics("wrist")
    if a.solve:
        caps = json.load(open(OUT / "capturas.json")); good = [c for c in caps if c.get("pnp")]; print(f"{len(good)}/{len(caps)} capturas validas")
        res, tn = solve(good, geo); print("nominal MJCF: t(mm) =", np.round(tn, 1))
        for k, v in res.items(): print(f"{k:11s} t(mm)={np.round(v['t_mm'],1)}  dt_nominal={np.round(v['dt_vs_nominal_mm'],1)}  drot={v['drot_vs_nominal_deg']:.1f} deg | residuo marcadores: media {v['resid_mm_mean']:.1f} mm, max {v['resid_mm_max']:.1f} mm")
        json.dump(dict(nominal_t_mm=tn.tolist(), results=res, n=len(good)), open(OUT / "handeye.json", "w"), indent=1); print("guardado", OUT / "handeye.json"); return
    plan = json.load(open(a.plan)); idxs = list(range(1, len(plan) + 1))
    if a.only: idxs = [i for i in a.only if 1 <= i <= len(plan)]; plan = [plan[i - 1] for i in idxs]
    Q = [np.array(p["q"]) for p in plan]; dt = 1.0 / a.hz
    # ---- simulacion
    print(f"{len(Q)} poses | velocidad max {a.speed} rad/s"); route = [READY] + Q + [READY]; tot = 0.0; zmin = 1e9; bad = False
    for i, (q0, q1) in enumerate(zip(route[:-1], route[1:])):
        T = max(2.0, float(np.max(np.abs(q1 - q0))) / a.speed * 1.875); tot += T
        z = min(cp(q0 + minjerk(s) * (q1 - q0))[2] for s in np.linspace(0, 1, 40)); zmin = min(zmin, z)
        lim = bool(np.all(q1 >= kin.lo + 0.03) and np.all(q1 <= kin.hi - 0.03)); bad |= (not lim) or z < 25
        print(f" tramo {i:2d}: {T:4.1f} s | punto mas bajo del gripper {z:5.0f} mm (+{z-10:.0f} sobre tablero) | limites {lim}")
    print(f"duracion total ~{tot:.0f} s (sin pausas) | mas bajo global {zmin:.0f} mm")
    if bad: raise SystemExit("la simulacion marca un tramo inseguro: no ejecuto")
    if not a.go: print("SIMULACION OK (sin tocar el robot). Anade --go para ejecutar."); return
    cal = json.loads(CAL.read_text()); d = Driver(a.port); ids = {n: IDS[n] for n in IDS}; hold = False
    caps = json.load(open(OUT / a.caps)) if (a.append and (OUT / a.caps).exists()) else []
    try:
        raw0 = {n: d.r2(i, 56) for n, i in ids.items()}
        if any(v is None for v in raw0.values()): raise SystemExit("lectura de encoders incompleta; reintenta")
        q0 = to_model({**{n: float(v) for n, v in raw0.items()}}, cfg, cal)[:5].copy()
        dev = np.degrees(np.abs(q0[:4] - READY[:4]))
        if np.any(dev > 25): raise SystemExit(f"el brazo esta a {np.round(dev,0)} deg de ready: ejecuta antes control/go_ready.py")
        for n, i in ids.items():
            if n == "gripper": d.setup(i, 12, 600, 250)
            else: d.setup(i, 20, 400, a.torque)
            d.goal(i, int(raw0[n]))
        for n, i in ids.items(): d.torque_on(i)
        hold = True
        def conf(read, lim, i):
            v = read(i)
            if v is None or v <= lim: return v
            for _ in range(3):
                time.sleep(0.02); x = read(i)
                if x is None or x <= lim: return x
            return v
        def guard():
            for n, i in ids.items():
                cl = a.max_current_mA if n != "gripper" else 450; c = conf(d.current_mA, cl, i); t = conf(d.temp, a.max_temp, i)
                if c is not None and c > cl: raise RuntimeError(f"sobrecorriente {n}: {c:.0f} mA (confirmada)")
                if t is not None and t > a.max_temp: raise RuntimeError(f"temperatura {n}: {t} C (confirmada)")
        def read_q():
            r = {n: d.r2(i, 56) for n, i in ids.items()}
            return None if any(v is None for v in r.values()) else to_model({**{n: float(v) for n, v in r.items()}}, cfg, cal)[:5]
        q_prev = q0.copy(); qa = q0.copy()
        def goto(qt):
            nonlocal q_prev, qa
            T = max(2.0, float(np.max(np.abs(qt - qa))) / a.speed * 1.875); n = int(np.ceil(T / dt)); qs = qa.copy()
            for k in range(n):
                qc = qs + minjerk((k + 1) / n) * (qt - qs); qc = q_prev + np.clip(qc - q_prev, -a.max_step_rad, a.max_step_rad); qc = np.clip(qc, kin.lo + 0.03, kin.hi - 0.03); q_prev = qc.copy()
                rr = q_to_raw(qc, cfg, cal)
                for nme in ARM: d.goal(ids[nme], rr[nme])
                guard(); time.sleep(dt)
            for _ in range(15):                      # asentar: seguir enviando el objetivo final y vigilar
                rr = q_to_raw(qt, cfg, cal)
                for nme in ARM: d.goal(ids[nme], rr[nme])
                guard(); time.sleep(0.1)
            qa = qt.copy()
        for k_, (idx, qt) in enumerate(zip(idxs, Q)):
            print(f"\n>> pose {idx} ({k_+1}/{len(Q)})"); goto(qt); time.sleep(0.6)
            qs = [x for x in (read_q() for _ in range(5)) if x is not None]; qm = np.mean(qs, 0); Rg, tg = geo.gripper(qm); img = grab_wrist()
            cv2.imwrite(str(OUT / (f"calib_{idx:02d}.jpg" if a.target == "charuco" else f"wrist_{idx:02d}.jpg")), img); pnp = pnp_charuco(img, K, D) if a.target == "charuco" else pnp_from_frame(img, K, D, Rg, tg, geo.nominal_cam2gripper())
            caps = [c for c in caps if c.get("idx") != idx]; caps.append(dict(idx=idx, q=qm.tolist(), cmd=qt.tolist(), pnp=pnp)); json.dump(caps, open(OUT / a.caps, "w"), indent=1)
            print("   " + (f"{'esquinas ' + str(pnp['n_corners']) if 'n_corners' in pnp else 'marcadores ' + str(pnp['ids'])}, reproyeccion {pnp['reproj_px']:.2f} px" if pnp else "SIN deteccion valida: pose descartada") + f" | q medido {np.round(np.degrees(qm),1)}")
            if a.step and input("   Enter = siguiente pose, q = parar y volver a ready: ").strip().lower() == "q": break
        print("\n>> vuelta a ready"); goto(READY)
        print(f"\nCAPTURAS: {sum(1 for c in caps if c['pnp'])}/{len(caps)} validas. Ejecuta --solve. SOSTENIENDO con torque en ready (control/torque_off.py para soltar).")
    except BaseException as e:
        if hold:
            for n, i in ids.items():
                p = d.r2(i, 56)
                if p is not None:
                    try: d.goal(i, p)
                    except Exception: pass
        print("!!! DETENIDO:", e, "-> objetivo = posicion actual (SOSTENIDO)." if hold else ""); raise
    finally: d.close()

if __name__ == "__main__": main()
