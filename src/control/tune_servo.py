"""AFINADO P / D / I de UN servo, busqueda por coordenadas en el robot real. Por defecto SOLO COMPRUEBA holguras.

  ./py.sh control/tune_servo.py wrist_roll              # comprobacion (sin robot)
  ./py.sh control/tune_servo.py wrist_roll --go         # TABLERO VACIO; parte de park o ready

Por cada juego de ganancias, sobre --casilla a 45 mm: escalones de +-3, +-1 y +-0.5 deg (0.55 rad/s) volviendo al centro y un seno lento de +-2 deg.
Mide: error en reposo, sobrepaso, tiempo de asentamiento, rizado, error de seguimiento lento, corriente y temperatura.
Orden: P (24, 32) -> D (16, 48; 64 u 8 si el mejor queda en el extremo) -> I (1, 2, 4, 8; para en cuanto empeora o se rechaza) -> repite el original y el mejor.
Un juego se RECHAZA (y se vuelve en el acto a las ganancias originales) si oscila, sobrepasa demasiado, la orden se aleja de la medida o hay sobrecorriente.
Solo se escriben los registros 21 (P), 22 (D) y 23 (I) con el bloqueo (55) a 1, sin tocarlo; al terminar o ante cualquier fallo se restauran y verifican los originales."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config
from chess_board import Board
import tvlqr as T
from tvlqr_run import approach_path, swings

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/precision/tuning"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
REG = dict(P=21, D=22, I=23)
OFFS = [0, 3, 0, -3, 0, 1, 0, -1, 0, 0.5, 0, -0.5, 0]
HOLD_S, SINE_DEG, SINE_S = 1.7, 2.0, 5.0
MAX_OVERSHOOT, MAX_RIPPLE, MAX_LEAD_DEG, MAX_MA = 1.0, 0.45, 15.0, 600


class Rejected(Exception):
    pass


def score(m):
    """coste (deg): menor es mejor."""
    return m["err_reposo"] + 0.5 * m["seguimiento"] + 0.3 * m["sobrepaso"] + 0.5 * m["rizado"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("junta", choices=JOINTS); ap.add_argument("--casilla", default="d4"); ap.add_argument("--go", action="store_true")
    ap.add_argument("--port", default="/dev/ttyACM0"); ap.add_argument("--p_max", type=int, default=32); ap.add_argument("--i_max", type=int, default=8)
    ap.add_argument("--max_temp", type=int, default=52); ap.add_argument("--mejora_min", type=float, default=0.05, help="mejora relativa del coste para cambiar de ganancias")
    a = ap.parse_args()
    from calibrate_zero_readonly import Contact
    cfg = load_config(); kin = SO101Kin(cfg=cfg); board = Board(cfg, cfg["real_robot"].get("plays", "white")); cp = Contact(kin); j = JOINTS.index(a.junta); dt = T.DT
    ref = T.task_vertical(kin, cfg, board, a.casilla); q_hi, q_lo = ref.q0, ref.q[ref.label.index("cerrar")]; E = np.eye(5)[j]
    gmax = kin.model.joint("gripper").range[1]; clear = lambda Q: min(cp(q, gmax * 0.35)[2] for q in Q) - board.top_z * 1000
    c = clear([q_lo + E * np.radians(o) for o in OFFS]); print(f"{a.junta}: holgura minima de las ordenes {c:.0f} mm | ~35 s por juego de ganancias, 10-13 juegos")
    if c < 10: raise SystemExit("holgura insuficiente")
    if not a.go: print("COMPROBACION OK (sin tocar el robot). Anade --go."); return

    from mirror_raw_readonly import IDS, ARM, CAL, to_model
    from random_squares import Driver, q_to_raw
    cal = json.loads(CAL.read_text()); d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; sid = ids[a.junta]; hold = False; orig = None; results = []
    def retry(fn, what):
        for _ in range(5):
            v = fn()
            if v is not None: return v
            time.sleep(0.02)
        raise RuntimeError(f"bus sin respuesta ({what})")
    def set_gains(g):
        for k, addr in REG.items():
            for _ in range(5):
                d.w1(sid, addr, g[k]); time.sleep(0.03)
                if d.r1(sid, addr) == g[k]: break
            else: raise RuntimeError(f"no se pudo escribir {k}={g[k]}")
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
    def evaluate(g):
        move(q_hi); set_gains(g); time.sleep(0.4); move(q_lo, 0.25)
        ss, over, settle, rip, mAs = [], [], [], [], []; win = []
        def sample(t0, log):
            q = read(); qd = float(np.degrees(q[j])); ud = float(np.degrees(state["u"][j])); log.append((t0, ud, qd))
            win.append(qd); del win[:-30]
            if len(win) > 5 and swings(win, 0.3) >= 4: raise Rejected("oscilacion")
            if np.degrees(np.max(np.abs(state["u"] - q))) > MAX_LEAD_DEG: raise Rejected("orden lejos de la medida")
        prev = 0
        for k, off in enumerate(OFFS):
            log = []; move(q_lo + E * np.radians(off), rec=lambda t0: sample(t0, log)); t_end = time.time(); n = 0
            while time.time() - t_end < HOLD_S:
                t0 = time.time(); send(state["u"]); sample(t0, log)
                if n % 6 == 0: check(); mAs.append(retry(lambda: d.current_mA(sid), "corriente"))
                n += 1; time.sleep(max(0.0, dt - (time.time() - t0)))
            t = np.array([x[0] for x in log]); u = np.array([x[1] for x in log]); q = np.array([x[2] for x in log]); tail = t > t[-1] - 0.5
            fin = q[tail].mean(); ss.append(abs(u[-1] - fin)); rip.append(float(np.ptp(q[tail])))
            if k:
                s = np.sign(off - prev); over.append(max(0.0, float(np.max(s * (q - fin)))))
                bad = np.nonzero((np.abs(q - fin) > 0.18) & (t >= t_end))[0]; settle.append(float(t[bad[-1]] - t_end) if len(bad) else 0.0)
                if over[-1] > MAX_OVERSHOOT: raise Rejected(f"sobrepaso {over[-1]:.2f} deg")
            if rip[-1] > MAX_RIPPLE: raise Rejected(f"rizado en reposo {rip[-1]:.2f} deg")
            prev = off
        log = []; t0s = time.time()
        while (tt := time.time() - t0s) < SINE_S:
            t0 = time.time(); state["u"] = q_lo + E * np.radians(SINE_DEG * np.sin(2 * np.pi * tt / SINE_S)); send(state["u"]); sample(t0, log)
            time.sleep(max(0.0, dt - (time.time() - t0)))
        check(); e = np.array([x[1] - x[2] for x in log])
        return dict(err_reposo=float(np.mean(ss)), sobrepaso=float(np.mean(over)), sobrepaso_max=float(np.max(over)), asentamiento_s=float(np.mean(settle)), rizado=float(np.max(rip)),
                    seguimiento=float(np.sqrt(np.mean(e ** 2))), mA=float(np.mean(mAs)), mA_max=float(np.max(mAs)), temp=retry(lambda: d.temp(sid), "temp"))
    def trial(g, tag):
        try:
            m = evaluate(g); m["coste"] = score(m); r = dict(g=dict(g), fase=tag, ok=True, **m)
            print(f"  [{tag:6s}] P={g['P']:2d} D={g['D']:2d} I={g['I']:2d} | reposo {m['err_reposo']:.2f}  sobrepaso {m['sobrepaso']:.2f}/{m['sobrepaso_max']:.2f}  asent {m['asentamiento_s']:.2f}s  rizado {m['rizado']:.2f}  seguim {m['seguimiento']:.2f} deg | {m['mA']:.0f}/{m['mA_max']:.0f} mA {m['temp']} C | coste {m['coste']:.3f}", flush=True)
        except Rejected as ex:
            set_gains(orig); time.sleep(0.3); r = dict(g=dict(g), fase=tag, ok=False, motivo=str(ex)); win_reset()
            print(f"  [{tag:6s}] P={g['P']:2d} D={g['D']:2d} I={g['I']:2d} | RECHAZADO: {ex} (restauradas las originales)", flush=True)
        results.append(r); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{stamp}_{a.junta}.json").write_text(json.dumps(dict(junta=a.junta, original=orig, resultados=results), indent=1))
        return r
    def win_reset(): pass
    try:
        if retry(lambda: d.r1(sid, 55), "bloqueo") != 1: raise SystemExit("el registro de bloqueo no esta a 1: no escribo")
        orig = {k: retry(lambda: d.r1(sid, addr), k) for k, addr in REG.items()}; stamp = time.strftime("%Y%m%d_%H%M%S")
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
        state["u"] = q_hi.copy(); print(f"{a.junta}: originales {orig}", flush=True)
        base = trial(orig, "orig")
        if not base["ok"]: raise RuntimeError("las ganancias originales no pasan la prueba")
        best = base
        def consider(r):
            nonlocal best
            if r["ok"] and r["coste"] < best["coste"] * (1 - a.mejora_min): best = r; return True
            return False
        for p in (24, 32, 40):
            if p <= a.p_max and p != orig["P"]:
                r = trial({**orig, "P": p}, "P")
                if not r["ok"]: break
                consider(r)
        bp = dict(best["g"]); tried = {}
        for dv in (16, 48):
            if dv != bp["D"]: tried[dv] = consider(trial({**bp, "D": dv}, "D"))
        if best["g"]["D"] == 48: consider(trial({**bp, "D": 64}, "D"))
        elif best["g"]["D"] == 16: consider(trial({**bp, "D": 8}, "D"))
        bd = dict(best["g"])
        last = best["coste"]
        for iv in (1, 2, 4, 8):
            if iv > a.i_max: break
            r = trial({**bd, "I": iv}, "I")
            if not r["ok"] or r["coste"] > last * 1.03: break
            last = min(last, r["coste"]); consider(r)
        r0 = trial(orig, "rep_or"); r1 = trial(best["g"], "rep_mej") if best["g"] != orig else r0
        confirmed = r1["ok"] and r0["ok"] and r1["coste"] < r0["coste"] * (1 - a.mejora_min)
        chosen = best["g"] if confirmed else orig
        set_gains(orig); move(q_hi)
        (OUT / f"{stamp}_{a.junta}.json").write_text(json.dumps(dict(junta=a.junta, original=orig, resultados=results, elegido=chosen, confirmado=confirmed), indent=1))
        g_file = OUT / "ganancias.json"; G = json.loads(g_file.read_text()) if g_file.exists() else {}; G[a.junta] = chosen; g_file.write_text(json.dumps(G, indent=1))
        print(f"ELEGIDO {a.junta}: {chosen} ({'confirmado al repetir' if confirmed else 'no mejora de forma confirmada: se queda el original'}). SOSTENIENDO.")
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
        if orig is not None:
            try: set_gains(orig); print(f"[ganancias de {a.junta} restauradas: " + str({k: d.r1(sid, addr) for k, addr in REG.items()}) + "]")
            except Exception as e: print(f"!!! NO PUDE RESTAURAR {orig} en {a.junta}: {e}. Apagar la alimentacion de los servos y verificar.")
        d.close()


if __name__ == "__main__":
    main()
