"""CONFIRMACION del afinado P/D/I: lista fija de combinaciones, 3 repeticiones en orden aleatorio, escalones lentos Y rapidos, trazas guardadas. Reanudable. Por defecto SOLO muestra la cola.

  ./py.sh control/tune_confirm.py                      # cola y estado
  ./py.sh control/tune_confirm.py --go --max_s 480     # corre pruebas pendientes hasta agotar el tiempo (parte de park/ready; TABLERO VACIO)

Un juego RECHAZADO (oscilacion, sobrepaso, rizado, orden lejos de la medida, sobrecorriente) no se repite. Solo registros 21/22/23 (bloqueo 55=1 intacto) y velocidad/aceleracion en SRAM;
originales restaurados tras cada tanda y ante cualquier fallo. Resultados en reports/precision/tuning/confirm/."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config
from chess_board import Board
import tvlqr as T
from tvlqr_run import approach_path, swings
from tune_servo import JOINTS, REG, OFFS, HOLD_S, SINE_DEG, SINE_S, MAX_OVERSHOOT, MAX_RIPPLE, MAX_LEAD_DEG, MAX_MA, Rejected

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/precision/tuning/confirm"
ORIG = dict(P=16, D=32, I=0)
FAST_OFFS, FAST_HOLD_S, FAST_REG = [3, 0, -3, 0], 1.2, (100, 1800)      # (aceleracion, velocidad) como el modo rapido de pick_place_real
MAX_OVERSHOOT_FAST = 1.5
G = lambda p, d, i: dict(P=p, D=d, I=i)
COMBOS = ([("shoulder_pan", G(p, d, 0)) for p in (16, 20, 24) for d in (32, 48, 64)]
          + [(j, G(*g)) for j in ("shoulder_lift", "elbow_flex") for g in ((16, 32, 0), (32, 32, 1), (32, 32, 2), (32, 48, 1), (32, 48, 2))]
          + [(j, G(32, 32, i)) for j in ("wrist_flex", "wrist_roll") for i in (0, 1, 2)])
REPS = 3


def queue(seed=7):
    rng = np.random.default_rng(seed); q = []
    for r in range(REPS):
        for k in rng.permutation(len(COMBOS)): q.append(dict(rep=r, junta=COMBOS[k][0], g=COMBOS[k][1]))
    return q


def key(t): return f"{t['junta']}_P{t['g']['P']}D{t['g']['D']}I{t['g']['I']}"


def load_results():
    f = OUT / "resultados.json"
    return json.loads(f.read_text()) if f.exists() else []


def pending(res):
    done = {(key(r), r["rep"]) for r in res}; bad = {key(r) for r in res if not r["ok"]}
    return [t for t in queue() if (key(t), t["rep"]) not in done and key(t) not in bad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true"); ap.add_argument("--max_s", type=float, default=480); ap.add_argument("--casilla", default="d4")
    ap.add_argument("--port", default="/dev/ttyACM0"); ap.add_argument("--max_temp", type=int, default=52)
    a = ap.parse_args()
    res = load_results(); todo = pending(res)
    print(f"{len(COMBOS)} combinaciones x {REPS} = {len(queue())} pruebas | hechas {len(res)} | rechazadas {sum(not r['ok'] for r in res)} | pendientes {len(todo)} (~{len(todo)*45/60:.0f} min)")
    if not a.go or not todo: return
    from calibrate_zero_readonly import Contact
    from mirror_raw_readonly import IDS, ARM, CAL, to_model
    from random_squares import Driver, q_to_raw
    cfg = load_config(); kin = SO101Kin(cfg=cfg); board = Board(cfg, cfg["real_robot"].get("plays", "white")); cp = Contact(kin); dt = T.DT
    ref = T.task_vertical(kin, cfg, board, a.casilla); q_hi, q_lo = ref.q0, ref.q[ref.label.index("cerrar")]
    gmax = kin.model.joint("gripper").range[1]; clear = lambda Q: min(cp(q, gmax * 0.35)[2] for q in Q) - board.top_z * 1000
    if clear([q_lo + np.eye(5)[j] * np.radians(o) for j in range(5) for o in OFFS]) < 10: raise SystemExit("holgura insuficiente")
    cal = json.loads(CAL.read_text()); d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; hold = False; armed = False
    def retry(fn, what):
        for _ in range(5):
            v = fn()
            if v is not None: return v
            time.sleep(0.02)
        raise RuntimeError(f"bus sin respuesta ({what})")
    def set_gains(n, g):
        i = ids[n]
        for k, addr in REG.items():
            for _ in range(5):
                d.w1(i, addr, g[k]); time.sleep(0.03)
                if d.r1(i, addr) == g[k]: break
            else: raise RuntimeError(f"no se pudo escribir {k}={g[k]} en {n}")
    def read():
        r = {n: retry(lambda: d.r2(i, 56), n) for n, i in ids.items()}
        return to_model({**r, "gripper": 3900}, cfg, cal)[:5]
    def send(u):
        r = q_to_raw(u, cfg, cal)
        for n, i in ids.items(): d.goal(i, r[n])
    def check():
        for n, i in ids.items():
            for fn, lim, what in ((d.temp, a.max_temp, "temperatura"), (d.current_mA, MAX_MA, "corriente")):
                v = retry(lambda: fn(i), n)
                if v > lim:
                    again = []
                    for _ in range(3): time.sleep(0.03); again.append(fn(i))
                    if all(x is None or x > lim for x in again):
                        if what == "temperatura": raise RuntimeError(f"temperatura {n} {v} C (confirmada)")
                        raise Rejected(f"sobrecorriente {n} {v:.0f} mA")
    state = {"u": None}
    def move(tgt, speed=0.55, rec=None):
        u0 = state["u"]; n = max(1, int(np.ceil(np.max(np.abs(tgt - u0)) / (speed * dt))))
        for k in range(1, n + 1):
            t0 = time.time(); state["u"] = u0 + (tgt - u0) * (k / n); send(state["u"])
            if rec is not None: rec(t0)
            if k % 6 == 0: check()
            time.sleep(max(0.0, dt - (time.time() - t0)))
    def evaluate(n, g, trace):
        j = JOINTS.index(n); E = np.eye(5)[j]; win = []; mAs = []
        move(q_hi); set_gains(n, g); time.sleep(0.4); move(q_lo, 0.25)
        def sample(t0, log, phase):
            q = read(); qd = float(np.degrees(q[j])); ud = float(np.degrees(state["u"][j])); log.append((t0, ud, qd)); trace.append((t0, phase, ud, qd))
            win.append(qd); del win[:-30]
            if len(win) > 5 and swings(win, 0.3) >= (4 if phase < 2 else 5): raise Rejected("oscilacion")
            if np.degrees(np.max(np.abs(state["u"] - q))) > MAX_LEAD_DEG: raise Rejected("orden lejos de la medida")
        def steps(offs, hold_s, phase, fast):
            ss, over, settle, rip = [], [], [], []; prev = 0
            for k, off in enumerate(offs):
                log = []; win.clear()
                if fast: state["u"] = q_lo + E * np.radians(off); send(state["u"])
                else: move(q_lo + E * np.radians(off), rec=lambda t0: sample(t0, log, phase))
                t_end = time.time(); c = 0
                while time.time() - t_end < hold_s:
                    t0 = time.time(); send(state["u"]); sample(t0, log, phase)
                    if c % 6 == 0: check(); mAs.append(retry(lambda: d.current_mA(ids[n]), "corriente"))
                    c += 1; time.sleep(max(0.0, dt - (time.time() - t0)))
                t = np.array([x[0] for x in log]); u = np.array([x[1] for x in log]); q = np.array([x[2] for x in log]); tail = t > t[-1] - 0.5
                fin = q[tail].mean(); ss.append(abs(u[-1] - fin)); rip.append(float(np.ptp(q[tail])))
                if off != prev:
                    s = np.sign(off - prev); over.append(max(0.0, float(np.max(s * (q - fin)))))
                    bad = np.nonzero((np.abs(q - fin) > 0.18) & (t >= t_end))[0]; settle.append(float(t[bad[-1]] - t_end) if len(bad) else 0.0)
                    if over[-1] > (MAX_OVERSHOOT_FAST if fast else MAX_OVERSHOOT): raise Rejected(f"sobrepaso {over[-1]:.2f} deg{' (rapido)' if fast else ''}")
                if rip[-1] > MAX_RIPPLE: raise Rejected(f"rizado en reposo {rip[-1]:.2f} deg")
                prev = off
            return ss, over, settle, rip
        ss, over, settle, rip = steps(OFFS, HOLD_S, 0, False)
        log = []; win.clear(); t0s = time.time()
        while (tt := time.time() - t0s) < SINE_S:
            t0 = time.time(); state["u"] = q_lo + E * np.radians(SINE_DEG * np.sin(2 * np.pi * tt / SINE_S)); send(state["u"]); sample(t0, log, 1)
            time.sleep(max(0.0, dt - (time.time() - t0)))
        check(); err = np.array([x[1] - x[2] for x in log]); move(q_lo)
        try:
            d.setup(ids[n], FAST_REG[0], FAST_REG[1], 400)
            fss, fover, fsettle, frip = steps(FAST_OFFS, FAST_HOLD_S, 2, True)
        finally:
            d.setup(ids[n], 20, 400, 400)
        return dict(err_reposo=float(np.mean(ss + fss)), seguimiento=float(np.sqrt(np.mean(err ** 2))), sobrepaso=float(np.mean(over)), sobrepaso_rapido=float(np.mean(fover)),
                    asentamiento_s=float(np.mean(settle)), asentamiento_rapido_s=float(np.mean(fsettle)), rizado=float(max(rip + frip)), mA=float(np.mean(mAs)), mA_max=float(max(mAs)), temp=retry(lambda: d.temp(ids[n]), "temp"))
    try:
        for n, i in ids.items():
            if retry(lambda: d.r1(i, 55), "bloqueo") != 1: raise SystemExit(f"{n}: bloqueo distinto de 1: no escribo")
            g = {k: retry(lambda: d.r1(i, addr), k) for k, addr in REG.items()}
            if g != ORIG: raise SystemExit(f"{n} tiene ganancias {g} y no las originales {ORIG}: revisar antes de seguir")
        armed = True
        q_now = read(); park = json.loads((ROOT.parent / "configs/park_pose.json").read_text())["raw"]; q_park = to_model({**park, "gripper": 3900}, cfg, cal)[:5]
        if not any(np.max(np.abs(np.degrees(q_now - q))[1:4]) < 20 for q in (q_park, kin.q_ref, q_hi)): raise SystemExit("el brazo no esta cerca de park/ready: ejecuta go_park.py --go")
        path = approach_path(q_now, q_hi, dt)
        if clear(path[::3]) < 40: raise SystemExit("el acercamiento pasa demasiado bajo")
        raw0 = {n: retry(lambda: d.r2(i, 56), n) for n, i in ids.items()}
        for n, i in ids.items(): d.setup(i, 20, 400, 400); d.goal(i, raw0[n])
        for n, i in ids.items(): d.torque_on(i)
        hold = True
        for k, u in enumerate(path):
            t0 = time.time(); send(u)
            if k % 6 == 0: check()
            time.sleep(max(0.0, dt - (time.time() - t0)))
        state["u"] = q_hi.copy(); OUT.mkdir(parents=True, exist_ok=True); T0 = time.time()
        while (todo := pending(res)) and time.time() - T0 < a.max_s - 55:
            t = todo[0]; n, g = t["junta"], t["g"]; trace = []; tag = f"{key(t):32s} r{t['rep']}"
            try:
                m = evaluate(n, g, trace); r = dict(**t, ok=True, **m)
                print(f"  {tag} reposo {m['err_reposo']:.2f} seguim {m['seguimiento']:.2f} sobrep {m['sobrepaso']:.2f}/{m['sobrepaso_rapido']:.2f} asent {m['asentamiento_s']:.2f}/{m['asentamiento_rapido_s']:.2f} rizado {m['rizado']:.2f} | {m['mA']:.0f} mA {m['temp']} C", flush=True)
            except Rejected as ex:
                set_gains(n, ORIG); d.setup(ids[n], 20, 400, 400); r = dict(**t, ok=False, motivo=str(ex)); print(f"  {tag} RECHAZADO: {ex}", flush=True)
            if trace: np.save(OUT / f"traza_{key(t)}_r{t['rep']}.npy", np.array(trace))
            res.append(r); (OUT / "resultados.json").write_text(json.dumps(res, indent=1))
            move(q_hi); set_gains(n, ORIG)
        print(f"tanda terminada | pendientes {len(pending(res))} | temperaturas {[d.temp(i) for i in ids.values()]}. SOSTENIENDO.")
    except BaseException as e:
        if hold:
            for n, i in ids.items():
                p = d.r2(i, 56)
                if p is not None:
                    try: d.goal(i, p)
                    except Exception: pass
        print("!!! DETENIDO:", e)
        raise
    finally:
        if armed:
            fail = []
            for n in ARM:
                try: set_gains(n, ORIG)
                except Exception as e: fail.append(f"{n}: {e}")
            print("!!! NO PUDE RESTAURAR: " + "; ".join(fail) + ". Apagar la alimentacion y verificar." if fail else "[ganancias originales restauradas en las 5 juntas]")
        d.close()


if __name__ == "__main__":
    main()
