"""PRUEBA DE LA GANANCIA P de UN servo (registro 21), secuencia A-B-A: P=16 -> P nuevo -> P=16. Por defecto SOLO SIMULA/COMPRUEBA.

  ./py.sh control/prueba_p.py --junta elbow_flex --p 24            # comprueba holguras (sin robot)
  ./py.sh control/prueba_p.py --junta elbow_flex --p 24 --go       # TABLERO VACIO; parte de park o ready

Pose: sobre --casilla (d4), TCP a 45 mm. Escalones de +-0.5, +-1 y +-3 deg SOLO en la junta probada, volviendo cada vez al centro.
Mide: error en reposo (orden - encoder), rizado en reposo, corriente, temperatura, y con la camara de muneca donde queda la punta al volver al centro desde cada lado (histeresis).
El registro de bloqueo (55) debe estar a 1 y NO se toca: segun Feetech lo escrito asi no se guarda al apagar. Al terminar, o ante cualquier fallo, P se restaura al valor original y se verifica."""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config
from chess_board import Board
import tvlqr as T
from tvlqr_run import approach_path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/precision/prueba_p"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
OFFSETS_DEG = [0, 0.5, 0, -0.5, 0, 1, 0, -1, 0, 3, 0, -3, 0]
HOLD_S = 1.8
ADDR_P, ADDR_LOCK = 21, 55


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--junta", choices=JOINTS, default="elbow_flex"); ap.add_argument("--p", type=int, default=24)
    ap.add_argument("--casilla", default="d4"); ap.add_argument("--go", action="store_true"); ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--max_ripple_deg", type=float, default=0.8); ap.add_argument("--max_temp", type=int, default=55)
    a = ap.parse_args()
    if not 8 <= a.p <= 32: ap.error("--p debe estar entre 8 y 32 (valor de fabrica)")
    from calibrate_zero_readonly import Contact
    cfg = load_config(); kin = SO101Kin(cfg=cfg); board = Board(cfg, cfg["real_robot"].get("plays", "white")); cp = Contact(kin); j = JOINTS.index(a.junta); dt = T.DT
    ref = T.task_vertical(kin, cfg, board, a.casilla)
    q_hi, q_lo = ref.q0, ref.q[ref.label.index("cerrar")]
    gmax = kin.model.joint("gripper").range[1]; clear = lambda Q: min(cp(q, gmax * 0.35)[2] for q in Q) - board.top_z * 1000
    targets = [q_lo + np.eye(5)[j] * np.radians(o) for o in OFFSETS_DEG]
    c = clear(targets); print(f"{a.junta}: P original -> {a.p} -> original | holgura minima de las ordenes {c:.0f} mm | ~{3*(len(OFFSETS_DEG)*(HOLD_S+1)+8):.0f} s")
    if c < 10: raise SystemExit("holgura insuficiente")
    if not a.go: print("COMPROBACION OK (sin tocar el robot). Anade --go."); return

    from mirror_raw_readonly import IDS, ARM, CAL, to_model
    from random_squares import Driver, q_to_raw
    sys.path.insert(0, str(ROOT / "camera_calib")); import handeye_capture as HC, cv2
    from medir_punta_esquinas import medir
    cal = json.loads(CAL.read_text()); d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; sid = ids[a.junta]; hold = False; p0 = None
    def set_p(v):
        for _ in range(5):
            d.w1(sid, ADDR_P, v); time.sleep(0.05)
            if d.r1(sid, ADDR_P) == v: return
        raise RuntimeError(f"no se pudo escribir P={v} en {a.junta}")
    def read():
        r = {n: d.r2(i, 56) for n, i in ids.items()}
        if any(v is None for v in r.values()): return None
        return to_model({**r, "gripper": 3900}, cfg, cal)[:5]
    def send(u):
        r = q_to_raw(u, cfg, cal)
        for n, i in ids.items(): d.goal(i, r[n])
    def check():
        for n, i in ids.items():
            t, mA = d.temp(i), d.current_mA(i)
            if t is None or mA is None: raise RuntimeError(f"bus sin respuesta ({n})")
            if t > a.max_temp:                                   # confirmar en 3 relecturas: una lectura suelta del bus puede venir corrupta
                again = []
                for _ in range(3): time.sleep(0.03); again.append(d.temp(i))
                if all(x is None or x > a.max_temp for x in again): raise RuntimeError(f"temperatura {n} {t} C (confirmada: {again})")
                print(f"   (lectura suelta de temperatura {n} = {t} C, relecturas {again}: ignorada)")
            if mA > 600:
                time.sleep(0.05)
                if (d.current_mA(i) or 0) > 600: raise RuntimeError(f"sobrecorriente {n} {mA:.0f} mA")
    def go_to(path):
        for k, u in enumerate(path):
            t0 = time.time(); send(u)
            if k % 5 == 0: check()
            time.sleep(max(0.0, dt - (time.time() - t0)))
    def ramp(u_from, u_to, speed=0.45):
        n = max(1, int(np.ceil(np.max(np.abs(u_to - u_from)) / (speed * dt))))
        return [u_from + (u_to - u_from) * (i / n) for i in range(1, n + 1)]
    try:
        if d.r1(sid, ADDR_LOCK) != 1: raise SystemExit("el registro de bloqueo no esta a 1: no escribo P")
        p0 = d.r1(sid, ADDR_P); q_now = read()
        if p0 is None or q_now is None: raise SystemExit("lectura incompleta")
        park = json.loads((ROOT.parent / "configs/park_pose.json").read_text())["raw"]; q_park = to_model({**park, "gripper": 3900}, cfg, cal)[:5]
        if not any(np.max(np.abs(np.degrees(q_now - q))[1:4]) < 20 for q in (q_park, kin.q_ref, q_hi)): raise SystemExit("el brazo no esta cerca de park/ready: ejecuta go_park.py --go")
        path = approach_path(q_now, q_hi, dt)
        if clear(path[::3]) < 40: raise SystemExit("el acercamiento pasa demasiado bajo")
        raw0 = {n: d.r2(i, 56) for n, i in ids.items()}
        for n, i in ids.items(): d.setup(i, 20, 400, 400); d.goal(i, raw0[n])
        for n, i in ids.items(): d.torque_on(i)
        hold = True; go_to(path)
        OUT.mkdir(parents=True, exist_ok=True); stamp = time.strftime("%Y%m%d_%H%M%S"); results = []
        u = q_hi.copy()
        for phase, P in enumerate((p0, a.p, p0)):
            go_to(ramp(u, q_hi)); u = q_hi.copy(); set_p(P); time.sleep(0.5)
            go_to(ramp(u, q_lo, 0.2)); u = q_lo.copy(); prev = 0
            with open(OUT / f"{stamp}_{a.junta}_f{phase}_P{P}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["t", "offset_deg", "u_deg", "q_deg", "mA"])
                for k, (off, tgt) in enumerate(zip(OFFSETS_DEG, targets)):
                    go_to(ramp(u, tgt)); u = tgt.copy(); t0 = time.time(); tail = []; mAs = []; n = 0
                    while time.time() - t0 < HOLD_S:
                        t1 = time.time(); send(u); q = read()
                        if q is None: raise RuntimeError("bus sin respuesta")
                        mA = d.current_mA(sid); w.writerow([round(t1, 3), off, round(float(np.degrees(u[j])), 3), round(float(np.degrees(q[j])), 3), mA])
                        if np.degrees(np.max(np.abs(u - q))) > 15: raise RuntimeError("orden demasiado lejos de la medida")
                        if t1 - t0 > HOLD_S - 0.7: tail.append(np.degrees(u[j] - q[j])); mAs.append(mA or 0)
                        if n % 5 == 0: check()
                        n += 1; time.sleep(max(0.0, dt - (time.time() - t1)))
                    ripple = float(np.ptp(tail))
                    if ripple > a.max_ripple_deg: raise RuntimeError(f"vibracion: rizado {ripple:.2f} deg en reposo con P={P}")
                    row = dict(fase=phase, P=P, paso=k, offset=off, desde=prev, error_deg=float(np.mean(tail)), rizado_deg=ripple, mA=float(np.mean(mAs)), temp=d.temp(sid))
                    if off == 0 and k:
                        img = OUT / f"{stamp}_{a.junta}_f{phase}_P{P}_k{k:02d}.jpg"
                        try:
                            cv2.imwrite(str(img), HC.grab_wrist()); m = medir(a.casilla, 12, img)
                            if "centro_px" in m: row.update(px=m["centro_px"], escala=m["escala"], cruces=m["n"], rms_px=m["rms_px"])
                        except Exception as e: print(f"   (sin foto: {e})")
                    results.append(row); prev = off
            r = [x for x in results if x["fase"] == phase]
            print(f"fase {phase} P={P}: |error| medio {np.mean([abs(x['error_deg']) for x in r]):.2f} deg, rizado max {max(x['rizado_deg'] for x in r):.2f} deg, corriente media {np.mean([x['mA'] for x in r]):.0f} mA, temp {r[-1]['temp']} C", flush=True)
        (OUT / f"{stamp}_{a.junta}_resumen.json").write_text(json.dumps(results, indent=1))
        set_p(p0); go_to(ramp(u, q_hi))
        print(f"\n{'fase':>4s} {'P':>3s} | histeresis al volver al centro (encoder, deg) | idem punta segun camara (mm, entre llegar desde + y desde -)")
        for phase in range(3):
            z = [x for x in results if x["fase"] == phase and x["offset"] == 0 and x["paso"]]
            enc = np.mean([x["error_deg"] for x in z if x["desde"] > 0]) - np.mean([x["error_deg"] for x in z if x["desde"] < 0])
            up = [x["px"] for x in z if "px" in x and x["desde"] > 0]; dn = [x["px"] for x in z if "px" in x and x["desde"] < 0]
            cam = f"{np.linalg.norm(np.mean(up, 0) - np.mean(dn, 0)) / np.mean([x['escala'] for x in z if 'px' in x]):.2f}" if up and dn else "sin medida"
            print(f"{phase:4d} {z[0]['P']:3d} | {enc:+.2f} | {cam}")
        print(f"\nP restaurada a {d.r1(sid, ADDR_P)}. Resultados en {OUT}. SOSTENIENDO: aparcar con go_park.py --go --release")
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
        if p0 is not None:
            try: set_p(p0); print(f"[P de {a.junta} = {d.r1(sid, ADDR_P)}]")
            except Exception as e: print(f"!!! NO PUDE RESTAURAR P={p0} en {a.junta}: {e}. Se recupera apagando la alimentacion de los servos (verificar despues).")
        d.close()


if __name__ == "__main__":
    main()
