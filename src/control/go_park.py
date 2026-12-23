#!/usr/bin/env python3
"""[go_park] Aparca el brazo en la pose retraida de control/park_pose.json (shoulder_lift casi sin carga) y despues gira el PAN a --pan_deg
(por defecto -95: el brazo queda fuera del campo de la camara fija). Fase A: retrae (pan fijo en su valor actual); fase B: gira el pan.
Sin --go solo SIMULA (no abre torque ni mueve). Gripper no se toca; el roll se mantiene en su raw actual.
  ./py.sh control/go_park.py            # simula
  ./py.sh control/go_park.py --go [--release]   # mueve; --release apaga el torque al llegar (la pose se sostiene sola, ~0 mA)
Seguridad: par limitado, objetivo=posicion actual antes de activar torque, guard corriente/temperatura confirmado en 3 relecturas
(umbral de temperatura 60: aparcar es la accion que ENFRIA; no abortar a mitad de camino). Ante fallo sostiene la posicion actual. Solo SRAM."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refine import refine
from so101_kin import load_config
from mirror_raw_readonly import IDS, ARM, CAL, to_model
from random_squares import Driver, q_to_raw

PARK = json.loads((Path(__file__).resolve().parents[2] / "configs/park_pose.json").read_text())["raw"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.55, help="rad/s maximo por junta (limite del servo ~0.61)")
    ap.add_argument("--pan_deg", type=float, default=-95.0)
    ap.add_argument("--torque", type=int, default=400)
    ap.add_argument("--max_current_mA", type=float, default=600)
    ap.add_argument("--max_temp", type=int, default=60)
    ap.add_argument("--hz", type=float, default=30)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--go", action="store_true"); ap.add_argument("--release", action="store_true"); ap.add_argument("--si_ya_park", action="store_true", help="si el brazo ya esta aparcado, no hace nada"); ap.add_argument("--agil", action="store_true", help="aparcar rapido: ~1.1 rad/s, sin refinado fino; si ya esta aparcado no hace nada")
    ap.add_argument("--solo_en_park", action="store_true", help="recupera el par únicamente si el brazo está junto a PARK")
    a = ap.parse_args()
    cfg = load_config(); cal = json.loads(CAL.read_text())
    d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; hold = False
    try:
        for n, i in ids.items():
            if d.r1(i, 40) is None: raise SystemExit(f"{n} no responde")
        raw0 = {n: d.r2(i, 56) for n, i in ids.items()}
        if any(v is None for v in raw0.values()): raise SystemExit("lectura de posicion incompleta; reintenta")
        q = to_model({**raw0, "gripper": 3900}, cfg, cal)[:5]
        qp = to_model({**{n: PARK[n] for n in ARM}, "gripper": 3900}, cfg, cal)[:5]
        q_now = np.r_[q[:4], 0.0]; roll_fixed = int(raw0["wrist_roll"])
        qA = np.r_[q_now[0], qp[1:4], 0.0]                       # retraer con el pan actual
        qB = np.r_[np.radians(a.pan_deg), qp[1:4], 0.0]          # luego girar el pan
        error_park = max(abs(raw0[n] - PARK[n]) for n in ("shoulder_lift", "elbow_flex", "wrist_flex"))
        pan_en_park = abs(q[0] - qB[0]) < np.radians(3)
        if a.solo_en_park and (not pan_en_park or error_park >= 60):
            raise SystemExit("El brazo está fuera de PARK. Revisa la pose antes de continuar.")
        print("q actual (deg):", np.round(np.degrees(q[:4]), 1)); print("A (retraer):", np.round(np.degrees(qA[:4]), 1), "| B (pan):", np.round(np.degrees(qB[:4]), 1))
        dt = 1.0 / a.hz
        def nst(x, y): return max(1, int(np.ceil(np.max(np.abs(y[:4] - x[:4])) / (a.speed * dt))))
        nA, nB = nst(q_now, qA), nst(qA, qB); print(f"fase A {nA} pasos, fase B {nB} pasos, ~{(nA+nB)*dt:.1f} s")
        if a.agil:
            a.speed = 1.1; dt = 1.0 / a.hz; nA, nB = nst(q_now, qA), nst(qA, qB)
        if not a.go: print(f"SIMULACION (sin mover, ~{(nA+nB)*dt:.1f} s de recorrido). Usa --go para ejecutar."); return
        if (a.agil or a.si_ya_park) and error_park < 30 and pan_en_park:
            if a.release:
                for n, i in ids.items(): d.w1(i, 40, 0)
            print("ya estaba en PARK" + (". Torque OFF." if a.release else "")); return
        def tr(qq):
            r = q_to_raw(np.r_[qq[:4], q[4]], cfg, cal); r["wrist_roll"] = roll_fixed; return r
        sostener = tr(q_now)
        for n, i in ids.items():
            d.setup(i, *((60, 1200) if a.agil else (20, 400)), a.torque); d.goal(i, sostener[n])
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
        for x, y, ns, tag in ((q_now, qA, nA, "A"), (qA, qB, nB, "B")):
            for s in range(1, ns + 1):
                r = tr(x + (y - x) * s / ns)
                for n, i in ids.items(): d.goal(i, r[n])
                for n, i in ids.items():
                    c = confirm(d.current_mA, a.max_current_mA, i); t = confirm(d.temp, a.max_temp, i)
                    if c is not None and c > a.max_current_mA: raise RuntimeError(f"sobrecorriente {n}: {c:.0f} mA (confirmada)")
                    if t is not None and t > a.max_temp: raise RuntimeError(f"temperatura {n}: {t} C (confirmada)")
                time.sleep(dt)
            time.sleep(0.15 if a.agil else 0.5); print(f"fase {tag} lista")
        if a.agil:
            time.sleep(0.3); refine(d, ids, tr(qB), tol=12, max_iter=2, settle=0.25)
            for n, i in ids.items(): d.setup(i, 20, 400, a.torque)                   # se restauran velocidad y aceleracion normales
        else: refine(d, ids, tr(qB))
        fin = {n: d.r2(i, 56) for n, i in ids.items()}; print("raw final:", fin)
        print("temperaturas:", {n: d.temp(i) for n, i in ids.items()})
        if a.release:
            time.sleep(0.5)
            for n, i in ids.items(): d.torque_off(i) if hasattr(d, "torque_off") else d.w1(i, 40, 0)
            hold = False; print("PARK alcanzada. Torque OFF.")
        else: print("PARK alcanzada. Torque ON sosteniendo.")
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
        d.close()


if __name__ == "__main__":
    main()
