#!/usr/bin/env python3
"""Lleva el TCP (pads, gripper cerrado) a una casilla, a --hover_mm sobre el tablero, y lo deja sosteniendo. Gripper no se toca; roll fijo.
  python control/go_square.py g4            # solo PLAN en el modelo (sin tocar el robot)
  python control/go_square.py g4 --go       # ejecuta (par limitado, guard confirmado, objetivo=posicion actual al abortar)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refine import refine
import live_status
from so101_kin import SO101Kin, load_config
from chess_board import Board
from mirror_raw_readonly import IDS, ARM, CAL, to_model
from random_squares import Driver, q_to_raw, plan
from calibrate_zero_readonly import Contact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("square", nargs="?")
    ap.add_argument("--xyz", type=float, nargs=3, help="TCP en mm, marco del mundo (origen eje pan a nivel del tablon)")
    ap.add_argument("--tilt_deg", type=float, default=None, help="inclinacion FORZADA de la herramienta (hacia el radio) en --xyz; si falta, la minima alcanzable")
    ap.add_argument("--hover_mm", type=float, default=60.0)
    ap.add_argument("--min_clear_mm", type=float, default=25.0, help="holgura minima entre el punto mas bajo del gripper y el tablero en TODO el recorrido")
    ap.add_argument("--speed", type=float, default=0.25)
    ap.add_argument("--torque", type=int, default=400)
    ap.add_argument("--max_current_mA", type=float, default=600)
    ap.add_argument("--max_temp", type=int, default=55)
    ap.add_argument("--hz", type=float, default=20)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--port", default="/dev/ttyACM0")
    a = ap.parse_args()
    cfg = load_config(); cal = json.loads(CAL.read_text()); kin = SO101Kin(cfg=cfg)
    board = Board(cfg, cfg["real_robot"].get("plays", "white")); cp = Contact(kin)
    d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; hold = False
    try:
        raw0 = {n: d.r2(i, 56) for n, i in IDS.items()}
        if any(v is None for v in raw0.values()): raise SystemExit("lectura incompleta; reintenta")
        q6 = to_model(raw0, cfg, cal); q_now = q6[:5].copy(); q_now[4] = (q_now[4] + np.pi) % (2 * np.pi) - np.pi
        if a.xyz:
            tgt = np.array(a.xyz, float); a.square = "xyz"
            if a.tilt_deg is not None:
                u = tgt[:2] / np.linalg.norm(tgt[:2]); tt = np.radians(a.tilt_deg); zd = np.array([u[0] * np.sin(tt), u[1] * np.sin(tt), -np.cos(tt)])
                qx, info = kin.ik_multi(tgt / 1000, zd, None, q0=q_now, tries=8, margin=np.radians(2.5)); tilt = a.tilt_deg
            else:
                qx, info, tilt, _ = kin.ik_auto_tilt(tgt / 1000, q0=q_now, margin=np.radians(2.5), tilts_deg=(0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90))
            if not info["ok"]: raise SystemExit(f"punto {tgt} mm NO alcanzable (error pos {info['pos_err_m']*1000:.1f} mm)")
            qs = [qx]
            print(f"xyz: TCP objetivo {tgt} mm | inclinacion {tilt:.0f} deg")
        else:
            legs, skipped = plan(kin, board, [a.square], a.hover_mm / 1000, q_now)
            if not legs: raise SystemExit(f"{a.square} NO alcanzable a {a.hover_mm} mm: {skipped}")
            sq, qs, tilt = legs[0]
            c = board.square_center(a.square); tgt = np.array([c[0], c[1], board.top_z + a.hover_mm / 1000]) * 1000
            print(f"{a.square}: centro ({c[0]*1000:.0f}, {c[1]*1000:.0f}) mm, TCP objetivo z={tgt[2]:.0f} mm | inclinacion {tilt:.0f} deg")
        q_goal = qs[-1].copy(); q_goal[4] = q_now[4]       # roll: el actual (fijo)
        fk = kin.fk(q_goal)[0] * 1000
        print("q actual (deg):", np.round(np.degrees(q_now[:4]), 1), "-> objetivo", np.round(np.degrees(q_goal[:4]), 1))
        print("FK del objetivo (mm):", np.round(fk, 1), "| error vs objetivo (roll fijo):", np.round(fk - tgt, 1))
        # validacion del recorrido (interpolacion articular): altura minima del punto mas bajo del gripper y limites
        zmin, lim_ok = 1e9, True
        for s in np.linspace(0, 1, 80):
            qq = q_now + (q_goal - q_now) * s
            zmin = min(zmin, cp(qq)[2]); lim_ok &= bool(np.all(qq[:4] > kin.lo[:4] - np.radians(6)) and np.all(qq[:4] < kin.hi[:4] + np.radians(6)))
        print(f"punto mas bajo del gripper en el recorrido: z = {zmin:.0f} mm (tablero: {board.top_z*1000:.0f} mm) | juntas dentro de limites: {lim_ok}")
        if np.linalg.norm(fk - tgt) > 3: raise SystemExit("el roll fijo desplaza el TCP >3 mm; aborto")
        if zmin < board.top_z * 1000 + a.min_clear_mm: raise SystemExit(f"el recorrido baja a {zmin:.0f} mm: menos de {a.min_clear_mm:.0f} mm sobre el tablero; aborto")
        if not a.go: print("PLAN OK (sin tocar el robot). Anade --go para ejecutar."); return

        dt, vmax = 1.0 / a.hz, a.speed
        n_steps = max(1, int(np.ceil(np.max(np.abs(q_goal[:4] - q_now[:4])) / (vmax * dt))))
        print(f"{n_steps} pasos, ~{n_steps*dt:.1f} s")
        roll_fixed = int(raw0["wrist_roll"])
        def tr(qq):
            r = q_to_raw(np.r_[qq[:4], q6[4]], cfg, cal); r["wrist_roll"] = roll_fixed; return r
        for n, i in ids.items():
            d.setup(i, 20, 400, a.torque); d.goal(i, raw0[n])
        for n, i in ids.items(): d.torque_on(i)
        hold = True
        def confirm(read, limit, i):
            v = read(i)
            if v is None or v <= limit: return v
            for _ in range(3):
                time.sleep(0.02); w = read(i)
                if w is None or w <= limit: return w
            return v
        def publish(label, phase, pos=None):
            """TCP segun encoders -> reports/live_status.json (lo dibuja camera_calib/live_view.py). Solo lectura de posicion."""
            try:
                pp = pos if pos is not None else {n: float(d.r2(i, 56)) for n, i in ids.items()}
                if any(v is None or v != v for v in pp.values()): return
                qq_ = to_model({**{n: float(pp[n]) for n in ids}, "gripper": 3900.0}, cfg, cal)[:5]
                t_ = kin.fk(qq_)[0] * 1000; live_status.publish(label, t_, tgt, phase, float(np.linalg.norm(t_ - tgt)))
            except Exception:
                pass
        publish(a.square, "inicio")
        for s in range(1, n_steps + 1):
            if s % 3 == 0: publish(a.square, "moviendo")
            r = tr(q_now + (q_goal - q_now) * s / n_steps)
            for n, i in ids.items(): d.goal(i, r[n])
            for n, i in ids.items():
                cur = confirm(d.current_mA, a.max_current_mA, i); t = confirm(d.temp, a.max_temp, i)
                if cur is not None and cur > a.max_current_mA: raise RuntimeError(f"sobrecorriente {n}: {cur:.0f} mA (confirmada)")
                if t is not None and t > a.max_temp: raise RuntimeError(f"temperatura {n}: {t} C (confirmada)")
            time.sleep(dt)
        time.sleep(1.0)
        tg = tr(q_goal)
        print("corrigiendo error estacionario con los encoders...")
        refine(d, ids, tg, on_read=lambda pos: publish(a.square, "refinando", {**{n: pos[n] for n in pos}, "wrist_roll": float(raw0["wrist_roll"])}))
        publish(a.square, "llegada")
        fin = {n: d.r2(i, 56) for n, i in ids.items()}
        print("raw final:", fin, "| error (cuentas):", {n: (fin[n] - tg[n]) if fin[n] is not None else None for n in ids})
        qf = to_model({**{n: float(fin[n]) for n in ids}, "gripper": 3900.0}, cfg, cal)[:5]
        print("TCP segun encoders (mm):", np.round(kin.fk(qf)[0] * 1000, 1), " objetivo:", np.round(tgt, 1))
        print(f"{a.square} alcanzada. Torque ON sosteniendo. Para soltar: control/torque_off.py (sujeta el brazo)")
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
