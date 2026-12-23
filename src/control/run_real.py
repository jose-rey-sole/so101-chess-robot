#!/usr/bin/env python3
"""Ejecuta en el SO-101 REAL el mismo pick & place planificado/validado en simulacion.

    python run_real.py --src e2 --dst e4 --piece pawn --dry_run     # solo planifica y valida (sin hardware)
    python run_real.py --src e2 --dst e4 --piece pawn --speed 0.5   # ejecuta al 50 % de velocidad

ANTES: (1) sim_demo.py funciona,  (2) mirror_real_to_sim.py confirma signos/ceros,  (3) tablero y base en la
posicion de Fusion (T_base_to_board = (-120, 90) mm).  Primera vez: robot lejos de personas, mano en el cable
de alimentacion, --speed 0.3 y sin pieza.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config, HERE
from controller import ClosedLoopController, JointSegment
from chess_board import Board
from tasks import plan_pick_place
from vision_hook import NoVision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--piece", default="pawn", choices=["pawn", "rook", "knight", "bishop", "queen", "king"])
    ap.add_argument("--speed", type=float, default=0.4, help="factor de velocidad (0.1-1.0)")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--hz", type=float, default=None)
    a = ap.parse_args()

    cfg = load_config()
    board = Board(cfg, cfg["real_robot"].get("plays", "white"))
    kin = SO101Kin(cfg=cfg)
    piece_h = json.load(open(HERE.parents[1] / "hardware/model/pieces_info.json"))[a.piece]["height_m"]
    hz = a.hz or min(cfg["control"]["rate_hz"], 50)
    dt = 1.0 / hz

    if a.dry_run:
        q0 = kin.q_ref.copy()
        io = None
        g0 = 4.8
    else:
        from robot_io import LeRobotIO
        io = LeRobotIO(cfg)
        q6 = io.read_q()
        q0, g0 = q6[:5], q6[5]
    p0, R0 = kin.fk(q0)
    src, dst = board.square_center(a.src), board.square_center(a.dst)
    S, info = plan_pick_place(kin, board, cfg, src[:2], dst[:2], piece_h, p0, R0[:, 2], q0=q0)
    print(f"Plan {a.src}->{a.dst} ({a.piece}): inclinacion {info['tilt_deg']:.0f} deg, z agarre {info['z_grasp']*1000:.1f} mm")
    for s in S:
        T = s.T / a.speed
        print(f"  {s.label:20s} {T:5.1f} s" + (f"  gripper->{s.gripper:.2f} rad" if s.gripper is not None else ""))
    if a.dry_run:
        print("dry_run: sin hardware. OK."); return
    if input("Ejecutar en el robot real? [escribe 'si'] ").strip().lower() != "si":
        io.close(); return

    ctrl = ClosedLoopController(kin, cfg)
    ctrl.reset(q0)
    vision = NoVision()
    g_cmd = g0
    t_next = time.time()
    try:
        for seg in S:
            g_t = seg.gripper if seg.gripper is not None else g_cmd
            T = seg.T / a.speed
            n = int(np.ceil(T / dt))
            for i in range(n):
                t = (i + 1) * dt * a.speed
                q_meas = io.read_q()
                if isinstance(seg, JointSegment):
                    q_cmd = seg.sample_q(t)
                    ctrl.q_cmd = q_cmd.copy()
                else:
                    p_ref, v_ref, z_ref, x_ref = seg.sample(t)
                    q_cmd, _ = ctrl.step(q_meas[:5], p_ref, v_ref * a.speed, z_ref, x_ref, dt, ee_pos_meas=vision.estimate())
                g_cmd += np.clip(g_t - g_cmd, -3.0 * dt, 3.0 * dt)
                io.write_q(np.r_[q_cmd, g_cmd])
                t_next += dt
                time.sleep(max(0.0, t_next - time.time()))
    except KeyboardInterrupt:
        print("Interrumpido: se mantiene la ultima posicion.")
    finally:
        io.close()


if __name__ == "__main__":
    main()
