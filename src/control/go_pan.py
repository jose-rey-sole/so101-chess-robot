#!/usr/bin/env python3
"""[go_pan] Igual que go_ready pero con el PAN en --pan_deg (por defecto -95: el brazo plegado apunta hacia +X, fuera del tablero, para fotografiar el tablero libre). Lleva el brazo (IDs 1-5) desde su pose actual a READY (pan 0, lift +90, elbow -90, wflex 0) en interpolacion articular LENTA y
lo deja SOSTENIDO (torque ON) para medir. El gripper no se toca; el roll se mantiene en su raw actual (no cruza la costura).
  PYTHONPATH=/dev/shm/so101-phase1-deps:/dev/shm/so101-phase0-deps python control/go_ready.py [--speed 0.25]
Seguridad: par limitado, objetivo=posicion actual antes de activar torque, guard de corriente/temperatura CONFIRMADO en 3 relecturas,
y ante fallo escribe objetivo=posicion actual (sostiene). Solo SRAM. Apagar el torque despues: control/torque_off.py
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refine import refine
from so101_kin import load_config
from mirror_raw_readonly import IDS, ARM, CAL, to_model
from random_squares import Driver, q_to_raw

READY = np.array([0.0, np.pi / 2, -np.pi / 2, 0.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.25, help="rad/s maximo por junta"); ap.add_argument("--pan_deg", type=float, default=-95.0)
    ap.add_argument("--torque", type=int, default=400)
    ap.add_argument("--max_current_mA", type=float, default=600)
    ap.add_argument("--max_temp", type=int, default=55)
    ap.add_argument("--hz", type=float, default=20)
    ap.add_argument("--port", default="/dev/ttyACM0")
    a = ap.parse_args()
    cfg = load_config(); cal = json.loads(CAL.read_text())
    d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; hold = False
    try:
        for n, i in ids.items():
            if d.r1(i, 40) is None: raise SystemExit(f"{n} no responde")
        raw0 = {n: d.r2(i, 56) for n, i in ids.items()}
        if any(v is None for v in raw0.values()): raise SystemExit("lectura de posicion incompleta; reintenta")
        q = to_model({**raw0, "gripper": 3900}, cfg, cal)[:5]
        q_now = np.r_[q[:4], 0.0]; roll_fixed = int(raw0["wrist_roll"])
        q_goal = np.r_[np.radians(a.pan_deg), READY[1:], 0.0]
        print("q actual (deg):", np.round(np.degrees(q[:4]), 1), "-> READY con pan", a.pan_deg)
        dt, vmax = 1.0 / a.hz, a.speed
        n_steps = max(1, int(np.ceil(np.max(np.abs(q_goal[:4] - q_now[:4])) / (vmax * dt))))
        print(f"{n_steps} pasos, ~{n_steps*dt:.1f} s")
        def tr(qq):
            r = q_to_raw(np.r_[qq[:4], q[4]], cfg, cal); r["wrist_roll"] = roll_fixed; return r      # roll: raw actual, fijo
        for n, i in ids.items():
            d.setup(i, 20, 400, a.torque); d.goal(i, raw0[n])
        for n, i in ids.items(): d.torque_on(i)
        hold = True
        print("torque ON (par limitado), moviendo...")
        def confirm(read, limit, i):
            v = read(i)
            if v is None or v <= limit: return v
            for _ in range(3):
                time.sleep(0.02); w = read(i)
                if w is None or w <= limit: return w
            return v
        for s in range(1, n_steps + 1):
            qq = q_now + (q_goal - q_now) * s / n_steps
            r = tr(qq)
            for n, i in ids.items(): d.goal(i, r[n])
            for n, i in ids.items():
                c = confirm(d.current_mA, a.max_current_mA, i); t = confirm(d.temp, a.max_temp, i)
                if c is not None and c > a.max_current_mA: raise RuntimeError(f"sobrecorriente {n}: {c:.0f} mA (confirmada)")
                if t is not None and t > a.max_temp: raise RuntimeError(f"temperatura {n}: {t} C (confirmada)")
            time.sleep(dt)
        time.sleep(1.0)
        tg = tr(q_goal)
        print("corrigiendo error estacionario con los encoders...")
        refine(d, ids, tg)
        fin = {n: d.r2(i, 56) for n, i in ids.items()}
        print("raw final:", fin); print("error vs objetivo (cuentas):", {n: (fin[n] - tg[n]) if fin[n] is not None else None for n in ids})
        print("READY alcanzada. Torque ON sosteniendo. Para soltar: python control/torque_off.py")
    except BaseException as e:
        if hold:
            for n, i in ids.items():
                p = d.r2(i, 56)
                if p is not None:
                    try: d.goal(i, p)
                    except Exception: pass
        print("!!! DETENIDO:", e, "-> objetivo = posicion actual; SOSTENIDO." if hold else "")
        raise
    finally:
        d.close()


if __name__ == "__main__":
    main()
