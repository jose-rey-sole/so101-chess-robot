"""PRUEBA SIN PIEZA en el robot real de los controladores de control/tvlqr.py, y corrida de EXCITACION para identificar. Por defecto SOLO SIMULA.

  ./py.sh control/tvlqr_run.py d3 d5 --ctrl actual            # plan + comprobaciones en simulacion
  ./py.sh control/tvlqr_run.py d3 d5 --ctrl base  --go        # ejecuta (TABLERO VACIO; parte de la pose park o cerca de ready)
  ./py.sh control/tvlqr_run.py d4 d4 --excitacion --go        # escalones/senos pequenos alrededor del hover de d4
  ./py.sh control/tvlqr_run.py --analizar reports/tvlqr/runs/*_ref.csv

Recorre la jugada (descenso, pausa, ascenso, transporte, descenso, pausa, retirada) SIN mover el gripper. Registra ordenes, encoders y referencia en reports/tvlqr/runs/.
Seguros: servos a 400 pasos/s y acc 20 (los del modelo), par limitado, orden limitada a 0.55 rad/s, guardas de corriente/temperatura, de orden-medida y de error del TCP;
ante cualquier fallo o Ctrl+C: objetivo = posicion actual (SOSTIENE). Al terminar queda sosteniendo en el ultimo hover: aparcar con go_park.py --go."""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config
from chess_board import Board
import servo_model as SM
import tvlqr as T

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "reports/tvlqr/runs"
MIN_CLEAR_MM = 2.0          # holgura minima del gripper sobre el tablero durante la prueba
APPROACH_CLEAR_MM = 40.0    # idem durante el acercamiento articular


class Excitation:
    """orden = pose central + escalones y senos pequenos, una junta cada vez (lazo abierto)."""
    AMP = np.radians([4.0, 3.0, 3.0, 4.0, 5.0])

    def __init__(self, kin, q_center, dt=T.DT):
        U = []
        for j in range(5):
            a = self.AMP[j]
            for lvl in (0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 0.1, -0.1, 0):          # escalones: la zona muerta se ve en los pequenos
                u = np.zeros(5); u[j] = lvl * a; U += [u] * int(1.2 / dt)
            for period, amp in ((6.0, 1.0), (3.0, 0.6), (8.0, 0.2)):
                for i in range(int(period / dt)):
                    u = np.zeros(5); u[j] = amp * a * np.sin(2 * np.pi * i * dt / period); U.append(u)
        self.U = q_center + np.array(U); self.n = len(U); self.dt = dt; self.label = ["excitacion"] * self.n
        self.q = np.tile(q_center, (self.n, 1)); self.p = np.array([kin.fk(q_center)[0]] * self.n); self.q0 = q_center
        self.tau = SM.gravity_torque(kin, self.q)


class OpenLoop(T._Policy):
    def __init__(self, kin, ref): self.kin, self.ref = kin, ref
    def reset(self, q, u0): self.u1 = np.array(u0, float)
    def __call__(self, t, q, dt):
        self.u1 = self._limit(self.ref.U[self._idx(t)], dt); return self.u1.copy()


def swings(x, h):
    """numero de cambios de sentido con recorrido >= h en la senal x (oscilacion sostenida = muchos; un movimiento o un tiron = 0-2)."""
    n, d, ext = 0, 0, x[0]
    for v in x[1:]:
        if d >= 0 and v > ext: ext, d = v, 1
        elif d <= 0 and v < ext: ext, d = v, -1
        elif abs(v - ext) >= h:
            if d != 0: n += 1
            d = 1 if v > ext else -1; ext = v
    return n


def approach_path(q_from, q_to, dt, speed=0.45):
    """1) girar pan y roll con el brazo como esta, 2) llevar el resto al punto de partida (igual que el 'giro alto' del pick&place)."""
    q_mid = q_from.copy(); q_mid[0], q_mid[4] = q_to[0], q_to[4]; out = []
    for a, b in ((q_from, q_mid), (q_mid, q_to)):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / (speed * dt))))
        for i in range(1, n + 1):
            s = i / n; s = 10 * s**3 - 15 * s**4 + 6 * s**5; out.append(a + s * (b - a))
        out += [b] * int(0.3 / dt)
    return np.array(out)


def analyze(files, kin):
    keys = ["rms", "p95", "despegue_radial", "err_agarre", "err_suelta"]
    print(f"{'corrida':40s}" + "".join(f"{k:>17s}" for k in keys) + "   [mm]")
    for f in files:
        R = list(csv.DictReader(open(f)))
        t = np.array([float(r["t"]) for r in R]); Q = np.array([[float(r[f"q{j}"]) for j in range(5)] for r in R])
        class Ref: pass
        ref = Ref(); ref.dt = T.DT; n = int(round(t[-1] / ref.dt)) + 1; ref.n = n
        idx = [int(round(x / ref.dt)) for x in t]; ref.p = np.zeros((n, 3)); ref.label = [R[0]["label"]] * n
        for i, (k, r) in enumerate(zip(idx, R)):
            prev = idx[i - 1] + 1 if i else 0
            ref.p[prev:k + 1] = [float(r["px"]), float(r["py"]), float(r["pz"])]; ref.label[prev:k + 1] = [r["label"]] * max(0, k + 1 - prev)
        m = T.metrics(kin, ref, t, Q)
        print(f"{Path(f).stem:40s}" + "".join(f"{m.get(k, float('nan')):17.2f}" for k in keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?"); ap.add_argument("dst", nargs="?")
    ap.add_argument("--ctrl", choices=["actual", "base", "tvlqr", "hibrido"], default="base")
    ap.add_argument("--excitacion", action="store_true")
    ap.add_argument("--modelo", default=str(SM.MODEL_JSON), help="modelo de servo; debe haberse identificado con la misma P que se usa (--p)")
    ap.add_argument("--ganancias", default=None, help="json {junta: {P, D, I}} que se aplica SOLO durante la corrida y se restaura al terminar (no combinar con --p)")
    ap.add_argument("--sin_ajuste", action="store_true", help="usar los parametros por defecto del controlador aunque el modelo traiga un ajuste")
    ap.add_argument("--vertical", action="store_true", help="solo bajar y subir en vertical sobre la casilla ORIGEN (z 45-85 mm)")
    ap.add_argument("--go", action="store_true"); ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--torque", type=int, default=400); ap.add_argument("--max_current_mA", type=float, default=600); ap.add_argument("--max_temp", type=int, default=58)
    ap.add_argument("--lead_stop_deg", type=float, default=12.0); ap.add_argument("--err_stop_mm", type=float, default=30.0)
    ap.add_argument("--analizar", nargs="+")
    ap.add_argument("--p", type=int, default=None, help="ganancia P (registro 21) para --p_juntas SOLO durante la corrida; se restaura al terminar. La comprobacion en simulacion usa el modelo identificado con P=16")
    ap.add_argument("--p_juntas", nargs="+", default=["shoulder_lift", "elbow_flex"])
    ap.add_argument("--vel", type=float, default=0.4, help="factor de velocidad de la prueba --vertical")
    ap.add_argument("--max_vib_deg", type=float, default=0.35, help="paro si en lift/elbow/wflex la medida cambia de sentido 4 o mas veces en 1 s con recorridos de al menos estos grados")
    a = ap.parse_args()
    cfg = load_config(); kin = SO101Kin(cfg=cfg)
    if a.analizar: analyze(a.analizar, kin); return
    if not (a.src and a.dst): ap.error("faltan las casillas origen y destino")
    from calibrate_zero_readonly import Contact
    board = Board(cfg, cfg["real_robot"].get("plays", "white")); cp = Contact(kin); top = board.top_z * 1000
    P = SM.load(a.modelo); SM.MODEL_JSON = Path(a.modelo); model_p, tuned = T.model_info(a.modelo)
    if a.ganancias and a.p is not None: ap.error("usa --ganancias o --p, no ambos")
    gains = json.loads(Path(a.ganancias).read_text()) if a.ganancias else None
    if gains and not all(8 <= g["P"] <= 32 and 0 <= g["D"] <= 64 and 0 <= g["I"] <= 2 for g in gains.values()): ap.error("ganancias fuera de lo probado (P 8-32, D 0-64, I 0-2)")
    used_p = {n: g for n, g in gains.items() if g != dict(P=16, D=32, I=0)} if gains else ({} if a.p in (None, 16) else {n: a.p for n in a.p_juntas})
    if a.ctrl in ("base", "tvlqr", "hibrido") and not a.excitacion and model_p != used_p:
        raise SystemExit(f"el modelo {Path(a.modelo).name} se identifico con P {model_p or '16 en todas'} y esta corrida usa {used_p or '16 en todas'}: elige --modelo / --p coherentes")
    gmax = kin.model.joint("gripper").range[1]
    clear = lambda Q, step=3: min(cp(q, gmax * 0.35)[2] for q in Q[::step]) - top

    if a.p is not None and not 8 <= a.p <= 32: ap.error("--p debe estar entre 8 y 32")
    ref = T.task_vertical(kin, cfg, board, a.src, speed=a.vel) if a.vertical else T.task(kin, cfg, board, a.src, a.dst)
    if a.vertical: a.dst = a.src
    if a.excitacion:
        ref = Excitation(kin, ref.q[0]); pol = OpenLoop(kin, ref); name = "excitacion"
        c = clear(ref.U, 1)
        print(f"excitacion alrededor del hover de {a.src}: {ref.n*ref.dt:.0f} s, holgura minima de las ordenes {c:.0f} mm")
        if c < APPROACH_CLEAR_MM: raise SystemExit("holgura insuficiente: no se ejecuta")
    else:
        name = a.ctrl + ("_vert" if a.vertical else ""); kw = {} if a.sin_ajuste else dict(tuned.get(a.ctrl, {}))
        if a.ctrl == "hibrido": kw["tvlqr"] = {} if a.sin_ajuste else dict(tuned.get("tvlqr", {}))
        pol = T.make(kin, ref, P, a.ctrl, **kw)
        print(f"modelo {Path(a.modelo).name} | parametros del controlador {kw or 'por defecto'}")
        print(f"{a.src}->{a.dst} con '{a.ctrl}': {ref.n*ref.dt:.0f} s; comprobando en simulacion (nominal + 6 plantas perturbadas)...")
        rng = np.random.default_rng(0); worst_c, worst_e = 1e9, 0.0
        for i, pl in enumerate([P] + [SM.perturb(P, rng) for _ in range(6)]):
            t, Q, U = T.simulate(kin, ref, pol, pl, np.random.default_rng(i)); m = T.metrics(kin, ref, t, Q)
            worst_c = min(worst_c, clear(Q)); worst_e = max(worst_e, m["p95"])
            if i == 0: print("   nominal:", {k: round(v, 2) for k, v in m.items()})
        print(f"   peor caso: holgura {worst_c:.1f} mm, error p95 {worst_e:.1f} mm")
        if worst_c < MIN_CLEAR_MM or worst_e > a.err_stop_mm / 2: raise SystemExit("la simulacion no pasa: no se ejecuta")
    if not a.go: print("SIMULACION OK (sin tocar el robot). Anade --go para ejecutar con el TABLERO VACIO."); return

    from mirror_raw_readonly import IDS, ARM, CAL, to_model
    from random_squares import Driver, q_to_raw
    cal = json.loads(CAL.read_text()); d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; hold = False; p_orig = {}
    def set_p(i, v, reg=21):
        for _ in range(5):
            d.w1(i, reg, v); time.sleep(0.05)
            if d.r1(i, reg) == v: return
        raise RuntimeError(f"no se pudo escribir {v} en el registro {reg} del servo {i}")
    try:
        def read():
            r = {n: d.r2(i, 56) for n, i in ids.items()}
            return None if any(v is None for v in r.values()) else to_model({**r, "gripper": 3900}, cfg, cal)[:5]
        raw0 = {n: d.r2(i, 56) for n, i in ids.items()}; q_now = read()
        if q_now is None or any(v is None for v in raw0.values()): raise SystemExit("lectura de encoders incompleta")
        park = json.loads((Path(__file__).resolve().parents[2] / "configs/park_pose.json").read_text())["raw"]
        q_park = to_model({**park, "gripper": 3900}, cfg, cal)[:5]
        near = lambda q: np.max(np.abs(np.degrees(q_now - q))[1:4]) < 20
        if not (near(q_park) or near(kin.q_ref) or near(ref.q0)): raise SystemExit("el brazo no esta cerca de park, ready ni del inicio: ejecuta antes go_park.py --go")
        path = approach_path(q_now, ref.q0, ref.dt); c = clear(path)
        print(f"acercamiento: {len(path)*ref.dt:.1f} s, holgura minima {c:.0f} mm")
        if c < APPROACH_CLEAR_MM: raise SystemExit("el acercamiento pasa demasiado bajo: no se ejecuta")
        for n, i in ids.items(): d.setup(i, 20, 400, a.torque); d.goal(i, raw0[n])
        if a.p is not None:                                                # P se escribe con el par APAGADO o sosteniendo la posicion actual; el registro de bloqueo (55) no se toca
            for n in a.p_juntas:
                i = ids[n]; v = d.r1(i, 21)
                if d.r1(i, 55) != 1 or v is None: raise SystemExit(f"{n}: bloqueo distinto de 1 o P ilegible: no escribo")
                p_orig[(i, 21)] = v; set_p(i, a.p); print(f"P de {n}: {v} -> {a.p}")
        if gains:
            for n, g in gains.items():
                i = ids[n]
                if d.r1(i, 55) != 1: raise SystemExit(f"{n}: bloqueo distinto de 1: no escribo")
                for k, reg in (("P", 21), ("D", 22), ("I", 23)):
                    v = d.r1(i, reg)
                    if v is None: raise SystemExit(f"{n}: {k} ilegible")
                    p_orig[(i, reg)] = v; set_p(i, g[k], reg)
                print(f"ganancias de {n}: P {g['P']} D {g['D']} I {g['I']}")
        for n, i in ids.items(): d.torque_on(i)
        hold = True
        def send(u):
            r = q_to_raw(u, cfg, cal)
            for n, i in ids.items(): d.goal(i, r[n])
        def guard():
            for n, i in ids.items():
                for fn, lim, what in ((d.current_mA, a.max_current_mA, "corriente"), (d.temp, a.max_temp, "temperatura")):
                    vals = [fn(i)]
                    while vals[-1] is not None and vals[-1] > lim and len(vals) < 4: time.sleep(0.02); vals.append(fn(i))
                    if len(vals) == 4 and vals[-1] is not None and vals[-1] > lim: raise RuntimeError(f"{what} {n}: {vals[-1]:.0f} (confirmada)")
        for k, u in enumerate(path):
            t0 = time.time(); send(u)
            if k % 5 == 0: guard()
            time.sleep(max(0.0, ref.dt - (time.time() - t0)))
        time.sleep(1.0)
        # ---- el mismo estado inicial que en simulacion: orden sostenida = q_ref0 - caida modelada
        u0 = SM.command_for(P, ref.q0, ref.tau[0])
        for s in np.linspace(0, 1, int(1.0 / ref.dt))[1:]: send(ref.q0 + s * (u0 - ref.q0)); time.sleep(ref.dt)
        time.sleep(1.0)
        q = read()
        if q is None: raise RuntimeError("sin lectura al empezar")
        pol.reset(q, u0)
        RUNS.mkdir(parents=True, exist_ok=True); stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{name}{'_GOPT' if gains else ('' if a.p is None else f'_P{a.p}v{int(round(a.vel*100))}')}_{a.src}-{a.dst}"
        with open(RUNS / f"{stem}_ticks.csv", "w", newline="") as ft, open(RUNS / f"{stem}_ref.csv", "w", newline="") as fr:
            wt, wr = csv.writer(ft), csv.writer(fr); wr.writerow(["t", "label", "px", "py", "pz", "q0", "q1", "q2", "q3", "q4"])
            t0 = time.time(); t_prev = t0 - ref.dt; k = 0; bad = 0; miss = 0; win = []; vib_max = 0.0; z_floor = ref.p[:, 2].min() - 0.012
            while (t := time.time() - t0) < ref.n * ref.dt:
                now = time.time(); q = read()
                if q is None:
                    miss += 1
                    if miss > 5: raise RuntimeError("bus sin respuesta")
                    time.sleep(0.01); continue
                miss = 0; dt = float(np.clip(now - t_prev, 0.005, 0.12)); t_prev = now
                u = pol(t, q, dt); send(u); i = pol._idx(t)
                win = (win + [np.degrees(q[1:4])])[-30:]
                if len(win) > 5:
                    Qw = np.array(win); vib = max(swings(Qw[:, c], a.max_vib_deg) for c in range(3)); vib_max = max(vib_max, vib)
                    if vib >= 4: raise RuntimeError(f"vibracion: {vib} cambios de sentido de >= {a.max_vib_deg} deg en 1 s")
                    if not a.excitacion and kin.fk(q)[0][2] < z_floor: raise RuntimeError(f"sobrepaso: TCP a {kin.fk(q)[0][2]*1000:.0f} mm, mas de 12 mm bajo la referencia")
                wt.writerow([round(time.time(), 3), ref.label[i], 0, *np.round(q, 4), *np.round(u, 4), *np.round(u, 4)])
                wr.writerow([round(t, 3), ref.label[i], *np.round(ref.p[i], 5), *np.round(q, 5)])
                bad = bad + 1 if np.degrees(np.max(np.abs(u - q))) > a.lead_stop_deg else 0
                if bad >= 3: raise RuntimeError("orden demasiado lejos de la medida (lazo desbocado)")
                if getattr(pol, "stalled", False): raise RuntimeError("anti-windup: junta bloqueada (lejos de lo previsto); paro")
                if not a.excitacion and np.linalg.norm(kin.fk(q)[0] - ref.p[i]) * 1000 > a.err_stop_mm: raise RuntimeError(f"error del TCP > {a.err_stop_mm} mm")
                if k % 3 == 0: guard()
                k += 1; time.sleep(max(0.0, ref.dt - (time.time() - now)))
        print(f"cambios de sentido maximos en 1 s: {vib_max:.0f} | temperaturas {[d.temp(i) for i in ids.values()]} | corriente final mA {[d.current_mA(i) for i in ids.values()]}")
        print(f"LISTO. Registro: {RUNS / stem}_ref.csv ({k} ciclos, {ref.n*ref.dt/max(k,1)*1000:.0f} ms/ciclo). SOSTENIENDO: aparcar con go_park.py --go --release")
        if not a.excitacion: analyze([RUNS / f"{stem}_ref.csv"], kin)
    except BaseException as e:
        if hold:
            for n, i in ids.items():
                p = d.r2(i, 56)
                if p is not None:
                    try: d.goal(i, p)
                    except Exception: pass
        print("!!! DETENIDO:", e, "-> SOSTENIDO." if hold else "")
        raise
    finally:
        for (i, reg), v in p_orig.items():
            try: set_p(i, v, reg)
            except Exception as e: print(f"!!! NO PUDE RESTAURAR el registro {reg}={v} del servo {i}: {e}")
        if p_orig: print("P restaurada:" if not a.ganancias else "ganancias restauradas (servo, registro, valor):", {k: d.r1(*k) for k in p_orig} if not a.ganancias else [(i, r, d.r1(i, r)) for i, r in p_orig])
        d.close()


if __name__ == "__main__":
    main()
