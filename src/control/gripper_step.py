#!/usr/bin/env python3
"""Cierra el gripper en PASOS PEQUENOS con par limitado, midiendo carga y corriente en cada paso; para solo en cuanto nota contacto. NO toca el brazo.
  ./py.sh control/gripper_step.py --to 3250            # va (despacio) a esa posicion raw
  ./py.sh control/gripper_step.py --step 20 --n 1      # avanza N pasos de 20 cuentas (cierra), parando si hay contacto
  ./py.sh control/gripper_step.py --hold               # objetivo = posicion actual (deja de empujar)
Contacto = la posicion deja de avanzar hacia el objetivo (la carga solo se informa: durante el arranque da picos). Al contactar: objetivo = posicion actual."""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mirror_raw_readonly import IDS
from random_squares import Driver

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--to", type=int); ap.add_argument("--step", type=int); ap.add_argument("--n", type=int, default=1); ap.add_argument("--hold", action="store_true")
    ap.add_argument("--tq", type=int, default=60); ap.add_argument("--speed", type=int, default=150); ap.add_argument("--load_stop", type=int, default=25); ap.add_argument("--max_mA", type=float, default=250)
    ap.add_argument("--port", default="/dev/ttyACM0"); a = ap.parse_args()
    d = Driver(a.port); g = IDS["gripper"]
    def state():
        p = d.r2(g, 56); l = d.r2(g, 60); c = d.current_mA(g)
        return p, (None if l is None else (l & 1023)), c
    try:
        p, l, c = state(); print(f"inicio: raw {p}, carga {l} (0.1%), corriente {c} mA")
        if a.hold: d.goal(g, p); print("objetivo = posicion actual"); return
        d.setup(g, 12, a.speed, a.tq)
        goals = [a.to] if a.to is not None else [p + a.step * (k + 1) for k in range(a.n)]
        for goal in goals:
            goal = min(goal, 3900); d.goal(g, goal); t0 = time.time(); last = None; stuck = 0
            while time.time() - t0 < 6.0:
                time.sleep(0.12); p, l, c = state()
                if p is None: continue
                if c is not None and c > a.max_mA: d.goal(g, p); print(f"!! corriente {c:.0f} mA > {a.max_mA}: paro en raw {p}"); return
                if abs(p - goal) < 6: break
                stuck = stuck + 1 if (last is not None and abs(p - last) < 2) else 0; last = p
                if stuck >= 6: d.goal(g, p); print(f"CONTACTO por parada: raw {p} (objetivo era {goal}), carga {l}: objetivo = {p}"); return
            p, l, c = state(); print(f"paso -> objetivo {goal}: raw {p}, carga {l}, corriente {c} mA")
    finally: d.close()

if __name__ == "__main__": main()
