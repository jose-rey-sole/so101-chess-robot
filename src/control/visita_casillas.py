"""VISITA DE CASILLAS con medida por CAMARA: recorre las casillas en arco, baja a la altura de agarre, para, fotografia con la camara de muneca y mide el error punta-centro con el propio tablero. Sin pieza. Por defecto SOLO SIMULA.

  ./py.sh control/visita_casillas.py d5 d3 f5 b4 d4 e6 --ctrl hibrido           # simulacion y comprobaciones
  ./py.sh control/visita_casillas.py d5 d3 f5 b4 d4 e6 --ctrl hibrido --go      # TABLERO VACIO; parte de park o ready

Usa las ganancias de --ganancias (restauradas al terminar), el modelo --modelo y los parches de compensacion actuales (iguales para todos los controladores; no se modifican).
Durante la foto el reloj de la trayectoria se detiene y los servos sostienen la ultima orden. Resultados en reports/precision/visitas/."""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config
from chess_board import Board
from controller import Segment, ArcSegment
from tasks import plan_pick_place
from tvlqr_run import approach_path, swings
import servo_model as SM
import tvlqr as T

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/precision/visitas"
Z_GRASP, HOLD_S = 0.0263, 1.8


def build(kin, cfg, board, squares, speed=0.4, tspeed=0.32, parches=None, optimizar=False, t_factor=0.85):
    """referencia + marcas, GUARDADAS en cache (clave: casillas, parches, velocidades, constantes y el codigo del planificador; si algo cambia se recalcula)."""
    here = Path(__file__).resolve().parent; patch = json.loads(Path(parches or ROOT / "reports/phase5_handeye/comp_destino_vs.json").read_text())
    code = [(here / f).read_text() for f in ("visita_casillas.py", "tasks.py", "controller.py", "chess_board.py", "opt_trayectoria.py")]
    key = T._key(list(squares), optimizar, t_factor, {sq: patch[sq] for sq in squares}, speed, tspeed, Z_GRASP, HOLD_S, code, cfg)
    def solve():
        ref, marks = _build(kin, cfg, board, squares, speed, tspeed, parches, optimizar, t_factor)
        return dict(p=ref.p, v=ref.v, z=ref.z, x=np.array(ref.x, float), q=ref.q, q0=ref.q0, tau=ref.tau, dt=np.array(ref.dt), label=np.array(ref.label),
                    msq=np.array([m[0] for m in marks]), mtilt=np.array([m[1] for m in marks]), mk=np.array([m[2] for m in marks]))
    d = T._cached("visita", key, solve); ref = T.Reference.__new__(T.Reference)
    ref.kin, ref.segs, ref.p, ref.v, ref.z, ref.x, ref.q, ref.q0, ref.tau = kin, None, d["p"], d["v"], d["z"], list(d["x"]), d["q"], d["q0"], d["tau"]
    ref.dt, ref.label, ref.n = float(d["dt"]), [str(s) for s in d["label"]], len(d["p"])
    return ref, [(str(s), float(t), int(k)) for s, t, k in zip(d["msq"], d["mtilt"], d["mk"])]


def _build(kin, cfg, board, squares, speed=0.4, tspeed=0.32, parches=None, optimizar=False, t_factor=0.85):
    """-> referencia continua y, por casilla, (nombre, inclinacion, indice de la ultima muestra de su pausa, objetivo con parche)."""
    patch = json.loads(Path(parches or ROOT / "reports/phase5_handeye/comp_destino_vs.json").read_text()); parts = []; info = []
    for sq in squares:
        xy = board.square_center(sq)[:2] + np.array(patch[sq], float) / 1000.0
        S, inf = None, None
        for extra in (0.028, 0.02, 0.012, 0.004):                              # el hover vertical mas alto que tenga solucion
            try:
                S, inf = plan_pick_place(kin, board, cfg, xy, xy, 0.039, kin.fk(kin.q_ref)[0], (0, 0, -1), q0=kin.q_ref, extra_h=extra, separate_tilts=True,
                                         closing_mode="tangential", z_grasp=Z_GRASP, vertical_hover=True, place_dz=0.0); break
            except RuntimeError: pass
        if S is None: raise RuntimeError(f"{sq}: sin trayectoria")
        down = next(s for s in S if s.label == "descenso"); up = next(s for s in S if s.label == "ascenso con pieza")
        parts.append((sq, down, up, inf["tilt_s_deg"]))
    segs = []; marks = []
    if optimizar:
        import opt_trayectoria as OT
        d0 = parts[0][1]; segs.append((Segment(d0.p0, d0.p1, d0.z0, d0.z1, d0.x_des, d0.T, label="descenso"), speed))
        for i, (sq, down, up, tilt) in enumerate(parts):
            p = down.p1; segs.append((Segment(p, p, down.z1, down.z1, down.x_des, HOLD_S, label="cerrar"), 1.0)); marks.append((sq, tilt, len(segs) - 1))
            if i + 1 < len(parts):
                nxt = parts[i + 1][1]; arc = ArcSegment(up.p1, nxt.p0, up.z1, nxt.z0, (down.x_des, nxt.x_des), 1.0, via_radius=0.17)
                T0 = up.T / speed + max(1.0, arc.length() / 0.10) / tspeed + nxt.T / speed          # duracion de los tres tramos actuales
                q_seed, _ = kin.ik_multi(down.p1, down.z1, down.x_des, q0=kin.q_ref, margin=0.02)
                ss, info = OT.optimized_leg(kin, down, nxt, q_seed, t_factor * T0, qd_max=0.45)
                print(f"   trayecto optimizado {sq}->{parts[i + 1][0]}: {info['T']:.1f} s (antes {T0:.1f} s) | vel. articular max {info['qd']:.2f} rad/s | radio min {info['r_min']*1000:.0f} mm | altura min entre pasillos {info['z_min_medio']*1000:.0f} mm")
                segs += [(s_, 1.0) for s_ in ss]
        up = parts[-1][2]; segs.append((Segment(up.p0, up.p1, up.z0, up.z1, up.x_des, up.T, label="ascenso"), speed))
        parts_loop = []
    else: parts_loop = parts
    for i, (sq, down, up, tilt) in enumerate(parts_loop):
        if i:
            prev = parts[i - 1][2]; x0 = prev.x_des; x1 = down.x_des
            arc = ArcSegment(prev.p1, down.p0, prev.z1, down.z0, (x0, x1), 1.0, via_radius=0.17, label="transporte"); arc.T = max(1.0, arc.length() / 0.10)
            segs.append((arc, tspeed))
        p = down.p1
        segs += [(Segment(down.p0, p, down.z0, down.z1, down.x_des, down.T, label="descenso"), speed), (Segment(p, p, down.z1, down.z1, down.x_des, HOLD_S, label="cerrar"), 1.0),
                 (Segment(up.p0, up.p1, up.z0, up.z1, up.x_des, up.T, label="ascenso"), speed)]
        marks.append((sq, tilt, len(segs) - 2))
    d0 = parts[0][1]; q_start, inf = kin.ik_multi(d0.p0, d0.z0, d0.x_des, q0=kin.q_ref, margin=0.02)
    if not inf["ok"]: raise RuntimeError("sin IK al inicio")
    ref = T.Reference(kin, segs, q_start, hold_s=0.3)
    ends = np.cumsum([int(np.ceil(s.T / sp / ref.dt)) for s, sp in segs])
    return ref, [(sq, tilt, int(ends[k]) - 1) for sq, tilt, k in marks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("casillas", nargs="+"); ap.add_argument("--ctrl", choices=["actual", "tvlqr", "hibrido", "suave"], default="hibrido")
    ap.add_argument("--modelo", default=str(ROOT / "reports/tvlqr/servo_model_GOPT_sin_integ.json")); ap.add_argument("--ganancias", default=str(ROOT / "reports/precision/tuning/confirm/ganancias_recomendadas.json"))
    ap.add_argument("--parches", default=None, help="json de compensacion por casilla (por defecto el actual; no se modifica)")
    ap.add_argument("--etiqueta", default="", help="sufijo para los resultados")
    ap.add_argument("--optimizar", action="store_true", help="trayectoria optimizada (opt_trayectoria.py) entre agarres, sin frenar en los hovers"); ap.add_argument("--t_factor", type=float, default=0.85, help="duracion inicial respecto a la trayectoria actual")
    ap.add_argument("--asentar_mm", type=float, default=0.0, help=">0: en cada pausa seguir controlando hasta que el error segun encoders baje de estos mm (estable 8 ciclos) antes de la foto")
    ap.add_argument("--asentar_max_s", type=float, default=6.0)
    ap.add_argument("--interp", type=int, default=1, choices=range(1, 7), help="ordenes intermedias por ciclo interpolando linealmente (2 = ~60 Hz, 4 = ~120 Hz); las 5 juntas van en un solo paquete")
    ap.add_argument("--go", action="store_true"); ap.add_argument("--port", default="/dev/ttyACM0"); ap.add_argument("--max_temp", type=int, default=58)
    a = ap.parse_args()
    from calibrate_zero_readonly import Contact
    cfg = load_config(); kin = SO101Kin(cfg=cfg); board = Board(cfg, cfg["real_robot"].get("plays", "white")); cp = Contact(kin); top = board.top_z * 1000
    gmax = kin.model.joint("gripper").range[1]; clear = lambda Q, s=3: min(cp(q, gmax * 0.35)[2] for q in Q[::s]) - top
    P = SM.load(a.modelo); tuned = T.model_info(a.modelo)[1]; gains = json.loads(Path(a.ganancias).read_text())
    ref, marks = build(kin, cfg, board, a.casillas, parches=a.parches, optimizar=a.optimizar, t_factor=a.t_factor)
    kw = dict(tuned.get(a.ctrl, {}))
    if a.ctrl == "hibrido": kw["tvlqr"] = dict(tuned.get("tvlqr", {}))
    print(f"{' '.join(a.casillas)} con '{a.ctrl}': {ref.n*ref.dt:.0f} s de movimiento; calculando y simulando...", flush=True)
    pol = T.make(kin, ref, P, a.ctrl, **kw); rng = np.random.default_rng(0); worst_c, worst_e = 1e9, 0.0
    for i, pl in enumerate([P] + [SM.perturb(P, rng) for _ in range(6)]):
        t, Q, _ = T.simulate(kin, ref, pol, pl, np.random.default_rng(i)); idx = np.clip(np.round(t / ref.dt).astype(int), 0, ref.n - 1)
        err = np.array([np.linalg.norm(kin.fk(q)[0] - ref.p[k]) * 1000 for q, k in zip(Q, idx)]); worst_c = min(worst_c, clear(Q)); worst_e = max(worst_e, float(np.percentile(err, 95)))
        if i == 0: print("   nominal, error en cada pausa (mm):", {sq: round(float(err[np.argmin(np.abs(idx - k))]), 2) for sq, _, k in marks})
        if getattr(pol, "stalled", False): raise SystemExit("la simulacion marca bloqueo: no se ejecuta")
    path_clear = clear(ref.q, 1)
    print(f"   peor caso simulado: holgura {worst_c:.1f} mm, error p95 {worst_e:.1f} mm | holgura de la referencia {path_clear:.1f} mm")
    if worst_c < 2.0 or worst_e > 15: raise SystemExit("la simulacion no pasa: no se ejecuta")
    if not a.go: print("SIMULACION OK (sin tocar el robot). Anade --go con el TABLERO VACIO."); return

    from mirror_raw_readonly import IDS, ARM, CAL, to_model
    from random_squares import Driver, q_to_raw
    sys.path.insert(0, str(ROOT / "camera_calib")); import handeye_capture as HC, cv2
    from medir_punta_esquinas import medir
    cal = json.loads(CAL.read_text()); d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; hold = False; orig = {}
    def retry(fn, what):
        for _ in range(5):
            v = fn()
            if v is not None: return v
            time.sleep(0.02)
        raise RuntimeError(f"bus sin respuesta ({what})")
    def setreg(i, reg, v):
        for _ in range(5):
            d.w1(i, reg, v); time.sleep(0.03)
            if d.r1(i, reg) == v: return
        raise RuntimeError(f"no se pudo escribir el registro {reg}={v} del servo {i}")
    def read():
        r = {n: retry(lambda: d.r2(i, 56), n) for n, i in ids.items()}
        return to_model({**r, "gripper": 3900}, cfg, cal)[:5]
    def send(u):
        r = q_to_raw(u, cfg, cal)
        if hasattr(d, "ph"):                                                       # escritura SINCRONA de la posicion objetivo (registro 42) de las 5 juntas en un solo paquete
            from scservo_sdk import GroupSyncWrite
            g = GroupSyncWrite(d.ph, d.pk, 42, 2)
            for n, i in ids.items(): g.addParam(i, [r[n] & 0xFF, (r[n] >> 8) & 0xFF])
            if g.txPacket() == 0: return
        for n, i in ids.items(): d.goal(i, r[n])
    def guard():
        for n, i in ids.items():
            for fn, lim, what in ((d.current_mA, 600, "corriente"), (d.temp, a.max_temp, "temperatura")):
                v = retry(lambda: fn(i), n)
                if v > lim:
                    again = []
                    for _ in range(3): time.sleep(0.03); again.append(fn(i))
                    if all(x is None or x > lim for x in again): raise RuntimeError(f"{what} {n} {v:.0f} (confirmada)")
    try:
        raw0 = {n: retry(lambda: d.r2(i, 56), n) for n, i in ids.items()}; q_now = read()
        park = json.loads((ROOT.parent / "configs/park_pose.json").read_text())["raw"]; q_park = to_model({**park, "gripper": 3900}, cfg, cal)[:5]
        if not any(np.max(np.abs(np.degrees(q_now - q))[1:4]) < 20 for q in (q_park, kin.q_ref, ref.q0)): raise SystemExit("el brazo no esta cerca de park/ready: ejecuta go_park.py --go")
        path = approach_path(q_now, ref.q0, ref.dt)
        if clear(path) < 40: raise SystemExit("el acercamiento pasa demasiado bajo")
        for n, i in ids.items(): d.setup(i, 20, 400, 400); d.goal(i, raw0[n])
        for n, g in gains.items():
            i = ids[n]
            if retry(lambda: d.r1(i, 55), n) != 1: raise SystemExit(f"{n}: bloqueo distinto de 1: no escribo")
            for k, reg in (("P", 21), ("D", 22), ("I", 23)): orig[(i, reg)] = retry(lambda: d.r1(i, reg), n); setreg(i, reg, g[k])
        for i in ids.values(): d.torque_on(i)
        hold = True
        for k, u in enumerate(path):
            t0 = time.time(); send(u)
            if k % 5 == 0: guard()
            time.sleep(max(0.0, ref.dt - (time.time() - t0)))
        time.sleep(0.8); u0 = SM.command_for(P, ref.q0, ref.tau[0])
        for s in np.linspace(0, 1, 30)[1:]: send(ref.q0 + s * (u0 - ref.q0)); time.sleep(ref.dt)
        time.sleep(0.8); pol.reset(read(), u0)
        OUT.mkdir(parents=True, exist_ok=True); stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{a.ctrl}{'_' + a.etiqueta if a.etiqueta else ''}"; results = []; pending = list(marks); win = []
        with open(OUT / f"{stem}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["t", "label", "px", "py", "pz", "q0", "q1", "q2", "q3", "q4", "u0", "u1", "u2", "u3", "u4"])
            start = time.time(); paused = 0.0; t_prev = start - ref.dt; n = 0; u_last = u0.copy()
            t_set = None; bien = 0
            while (t := time.time() - start - paused) < ref.n * ref.dt:
                if pending and t >= pending[0][2] * ref.dt:                  # fin de la pausa: el reloj se detiene mientras asienta
                    if t_set is None: t_set = time.time(); bien = 0
                    paused += t - pending[0][2] * ref.dt; t = pending[0][2] * ref.dt
                now = time.time(); q = read(); dt = float(np.clip(now - t_prev, 0.005, 0.12)); t_prev = now
                u_prev = u_last; u = pol(t, q, dt); u_last = u.copy(); i = pol._idx(t)
                for s_ in range(1, a.interp + 1):                          # interpolacion: en vez de un escalon por ciclo, a.interp escalones menores
                    send(u_prev + (u - u_prev) * (s_ / a.interp))
                    if s_ < a.interp: time.sleep(max(0.0, ref.dt * s_ / a.interp - (time.time() - now)))
                w.writerow([round(t, 3), ref.label[i], *np.round(ref.p[i], 5), *np.round(q, 5), *np.round(u, 5)])
                if getattr(pol, "stalled", False): raise RuntimeError("anti-windup: junta bloqueada")
                if np.degrees(np.max(np.abs(u - q))) > 12: raise RuntimeError("orden demasiado lejos de la medida")
                if np.linalg.norm(kin.fk(q)[0] - ref.p[i]) * 1000 > 30: raise RuntimeError("error del TCP > 30 mm")
                win = (win + [np.degrees(q[1:4])])[-30:]
                if len(win) > 5 and max(swings(np.array(win)[:, c], 0.35) for c in range(3)) >= 4: raise RuntimeError("vibracion")
                if n % 3 == 0: guard()
                n += 1
                listo = False
                if t_set is not None:
                    en = float(np.linalg.norm(kin.fk(q)[0] - ref.p[pending[0][2]]) * 1000)
                    bien = bien + 1 if en < a.asentar_mm else 0
                    listo = a.asentar_mm <= 0 or (bien >= 8 and time.time() - t_set > 0.3) or time.time() - t_set > a.asentar_max_s
                if listo:
                    asent_s = time.time() - t_set; asent_ok = a.asentar_mm > 0 and bien >= 8; t_set = None
                    sq, tilt, k = pending.pop(0); t_stop = time.time(); time.sleep(0.4)
                    q_cap = read(); img = OUT / f"{stem}_{sq}.jpg"; cv2.imwrite(str(img), HC.grab_wrist()); q_cap2 = read()
                    enc = (kin.fk(q_cap2)[0] - ref.p[k]) * 1000
                    r = dict(casilla=sq, asentamiento_s=round(asent_s, 2), asentado=asent_ok, inclinacion=tilt, enc_mm=enc.round(2).tolist(), movio_durante_foto_deg=float(np.degrees(np.max(np.abs(q_cap2 - q_cap)))), objetivo_mm=(ref.p[k] * 1000).round(2).tolist())
                    # TEMBLOR: muestreo rapido de los 5 encoders (cientos de Hz) sosteniendo la ultima orden
                    fast = []; tf = time.time()
                    while time.time() - tf < 1.2:
                        rr = [d.r2(i, 56) for i in ids.values()]
                        if all(v is not None for v in rr): fast.append([time.time() - tf] + rr)
                    F = np.array(fast, float); X = F[:, 1:] * 360 / 4096; np.save(OUT / f"{stem}_{sq}_rapido.npy", F)
                    r["temblor_deg_rms"] = X.std(0).round(3).tolist(); r["temblor_pp_deg"] = np.ptp(X, axis=0).round(3).tolist(); r["muestreo_hz"] = round(len(F) / 1.2)
                    try:
                        m = medir(sq, tilt, img, OUT / f"{stem}_{sq}_overlay.jpg"); r.update({kk: m[kk] for kk in ("ok", "motivo", "ex", "ey", "n", "rms_px") if kk in m})
                    except Exception as ex: r.update(ok=False, motivo=str(ex))
                    results.append(r); (OUT / f"{stem}.json").write_text(json.dumps(results, indent=1))
                    cam = f"camara eX {r['ex']:+.2f} eY {r['ey']:+.2f} mm ({r['n']} cruces)" if r.get("ok") else f"camara NO medible: {r.get('motivo')}"
                    print(f"  {sq}: encoders ({enc[0]:+.2f}, {enc[1]:+.2f}, {enc[2]:+.2f}) mm | {cam} | temblor en pausa p-p {r['temblor_pp_deg']} deg a {r['muestreo_hz']} Hz | asentar {r['asentamiento_s']:.1f} s{'' if a.asentar_mm <= 0 or r['asentado'] else ' (SIN asentar)'}", flush=True)
                    paused += time.time() - t_stop; t_prev = time.time() - ref.dt; win = []
                time.sleep(max(0.0, ref.dt - (time.time() - now)))
        print(f"LISTO. {OUT / stem}.json | temperaturas {[d.temp(i) for i in ids.values()]}. SOSTENIENDO: aparcar con go_park.py --go --release")
    except BaseException as e:
        if hold:
            for n_, i in ids.items():
                p = d.r2(i, 56)
                if p is not None:
                    try: d.goal(i, p)
                    except Exception: pass
        print("!!! DETENIDO:", e)
        raise
    finally:
        fail = []
        for (i, reg), v in orig.items():
            try: setreg(i, reg, v)
            except Exception as ex: fail.append(str(ex))
        if orig: print("!!! NO PUDE RESTAURAR ganancias: " + "; ".join(fail) if fail else "[ganancias originales restauradas]")
        d.close()


if __name__ == "__main__":
    main()
