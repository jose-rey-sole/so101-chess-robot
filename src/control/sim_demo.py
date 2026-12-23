#!/usr/bin/env python3
"""Demo en simulacion: pick & place de una pieza de ajedrez con tres estrategias de control.

  --mode open_loop         IK offline -> trayectoria articular -> se manda tal cual (sin realimentacion)
  --mode closed_loop       lazo cerrado cartesiano realimentando FK(encoders)
  --mode closed_loop_vision  idem, pero el error de la punta se mide con una estimacion EXTERNA de la pose del TCP
                           (emula camara/ArUco: verdad + ruido). Es el unico que corrige errores de calibracion.

  --miscal_deg 2.0         inyecta un cero mal calibrado de +-2 grados en cada junta (no visible en los encoders)

Ejemplos:
  python sim_demo.py --mode open_loop --miscal_deg 2
  python sim_demo.py --mode closed_loop_vision --miscal_deg 2 --viewer
  python sim_demo.py --src d7 --dst d5 --keep_others      # con todas las piezas (los dedos son anchos: puede chocar)
"""
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config, HERE
from controller import ClosedLoopController, JointSegment
from chess_board import Board
from robot_io import SimIO
from tasks import plan_pick_place


def piece_body(model, square):
    for i in range(model.nbody):
        n = model.body(i).name
        if n.startswith(f"piece_{square}_"):
            return n
    raise KeyError(f"no hay pieza en {square}")


def park_pieces(model, data, keep):
    """Aparta todas las piezas salvo `keep` (para un demo limpio: los dedos son anchos y las casillas de 3 cm)."""
    k = 0
    for i in range(model.nbody):
        n = model.body(i).name
        if n.startswith("piece_") and n != keep:
            adr = model.jnt_qposadr[model.body_jntadr[i]]
            data.qpos[adr:adr + 3] = [0.45 + 0.04 * (k % 8), 0.05 + 0.04 * (k // 8), 0.0]
            k += 1


def run(args):
    cfg = load_config()
    board = Board.from_fusion(cfg)
    model = mujoco.MjModel.from_xml_path(str(HERE / cfg["model"]["scene_xml"]))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    viewer = None
    if args.viewer:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(model, data)
    pname = piece_body(model, args.src)
    if not args.keep_others:
        park_pieces(model, data, pname)
    rng = np.random.default_rng(args.seed)
    calib = np.deg2rad(args.miscal_deg) * rng.choice([-1, 1], 5) if args.miscal_deg else None
    dt_sub = model.opt.timestep
    n_sub = int(round(1.0 / cfg["control"]["rate_hz"] / dt_sub))
    dt = n_sub * dt_sub
    io = SimIO(model, data, substeps=n_sub, calib_err_rad=calib, enc_noise_rad=np.deg2rad(0.04))
    # asentar en 'ready'
    data.ctrl[:] = model.key("ready").ctrl
    io.err[:5] = 0
    for _ in range(300):
        mujoco.mj_step(model, data)
    io.err[:5] = 0 if calib is None else calib
    data.ctrl[io.act[:5]] = data.qpos[io.qadr[:5]]
    kin = SO101Kin(cfg=cfg)
    gid = model.body(pname).id
    pz = data.xpos[gid].copy()
    import json
    kind = pname.split("_")[-1]
    piece_h = json.load(open(HERE.parents[1] / "hardware/model/pieces_info.json"))[kind]["height_m"]
    src = board.square_center(args.src)
    dst = board.square_center(args.dst)

    q0 = io.read_q()
    p0, R0 = kin.fk(q0[:5])
    S, info = plan_pick_place(kin, board, cfg, src[:2], dst[:2], piece_h, p0, R0[:, 2], q0=q0[:5])
    print(f"pieza {pname}: alto {piece_h*1000:.1f} mm | inclinacion de la pinza respecto a la vertical: "
          f"{info['tilt_deg']:.0f} deg | z agarre {info['z_grasp']*1000:.1f} mm | altura de aproximacion {info['hover_h']*1000:.0f} mm")

    ctrl = ClosedLoopController(kin, cfg)
    ctrl.reset(q0[:5])
    g_cmd = q0[5]
    log = []
    q_ol = None
    t_glob = 0.0
    for seg in S:
        if seg.gripper is not None:
            g_target = seg.gripper
        else:
            g_target = g_cmd
        n = int(np.ceil(seg.T / dt))
        is_joint = isinstance(seg, JointSegment)
        if args.mode == "open_loop" and not is_joint:      # IK offline a lo largo del tramo (calentada con la previa)
            qs = []
            qprev = io.read_q()[:5] if q_ol is None else q_ol
            for i in range(n + 1):
                p, v, z, x = seg.sample(i * dt)
                q, inf = kin.ik(p, z, x, q0=qprev, max_iters=60)
                qs.append(q); qprev = q
            q_ol = qprev
        for i in range(n):
            t = (i + 1) * dt
            q_meas = io.read_q()
            if is_joint:
                q_cmd = seg.sample_q(t)
                p_ref = kin.fk(q_cmd)[0]
                ctrl.q_cmd = q_cmd.copy()
                q_ol = q_cmd.copy()
            else:
                p_ref, v_ref, z_ref, x_ref = seg.sample(t)
                if args.mode == "open_loop":
                    q_cmd = qs[i + 1]
                else:
                    ee = None
                    if args.mode == "closed_loop_vision":
                        ee = io.tcp_truth() + rng.normal(0, args.vision_noise_mm * 1e-3, 3)
                    q_cmd, st = ctrl.step(q_meas[:5], p_ref, v_ref, z_ref, x_ref, dt, ee_pos_meas=ee)
            g_cmd += np.clip(g_target - g_cmd, -6.0 * dt, 6.0 * dt)
            io.write_q(np.r_[q_cmd, g_cmd])
            truth = io.tcp_truth()
            log.append((t_glob + t, np.linalg.norm(truth - p_ref), seg.label))
            if args.debug and seg.label == "ascenso con pieza" and len(log) % 10 == 0:
                for ci in range(data.ncon):
                    c = data.contact[ci]
                    b1, b2 = model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name
                    if pname in (b1, b2) and "world" not in (b1, b2):
                        f6 = np.zeros(6); mujoco.mj_contactForce(model, data, ci, f6)
                        print("     contact", b1, c.geom1, b2, c.geom2, "pos(mm)", np.round(c.pos * 1000, 1), "n", np.round(c.frame[:3], 2), "f", np.round(f6[:3], 2), "dist(mm)", round(c.dist * 1000, 2))
            if args.debug and (len(log) % 20 == 0):
                cs = [(model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name) for c in data.contact[:data.ncon]]
                cs = sorted({tuple(sorted(c)) for c in cs if pname in c})
                print(f"  t={t_glob+t:5.1f} {seg.label:18s} g={data.qpos[io.qadr[5]]:.2f} jaws={data.qpos[model.jnt_qposadr[model.joint('jaw_1_slide').id]]*1000:.1f},{data.qpos[model.jnt_qposadr[model.joint('jaw_2_slide').id]]*1000:.1f}mm "
                      f"tcp={np.round(truth*1000,0)} piece={np.round(data.xpos[gid]*1000,0)} com={np.round(data.xipos[gid]*1000,0)} zaxis={np.round(data.xmat[gid].reshape(3,3)[:,2],2)} tool_z={np.round(data.site_xmat[io.tcp].reshape(3,3)[:,2],3)} q={np.round(data.qpos[io.qadr[:5]],2)} tilt={data.xmat[gid].reshape(3,3)[2,2]:.2f} contacts={cs}")
            if viewer is not None:
                viewer.sync()
                time.sleep(dt * 0.5)
        t_glob += seg.T
    # asentar y evaluar
    for _ in range(100):
        io.write_q(np.r_[q_cmd, g_cmd])
    pe = data.xpos[gid].copy()
    err = np.linalg.norm(pe[:2] - dst[:2])
    upright = data.xmat[gid].reshape(3, 3)[2, 2]
    track = np.array([l[1] for l in log])
    by = {}
    for t, e, lab in log:
        by.setdefault(lab, []).append(e)
    print(f"[{args.mode} | miscal {args.miscal_deg} deg] error final pieza vs destino: {err*1000:.1f} mm | "
          f"vertical: {upright:.2f} | z pieza {pe[2]*1000:.1f} mm | error TCP vs ref RMS {np.sqrt((track**2).mean())*1000:.1f} mm, "
          f"max {track.max()*1000:.1f} mm")
    print("  error TCP medio por fase (mm):", {k: round(float(np.mean(v)) * 1000, 1) for k, v in by.items()})
    ok = err < 0.006 and upright > 0.95
    print("  RESULTADO:", "EXITO" if ok else "FALLO")
    return ok, err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="closed_loop", choices=["open_loop", "closed_loop", "closed_loop_vision"])
    ap.add_argument("--src", default="e2")
    ap.add_argument("--dst", default="e4")
    ap.add_argument("--miscal_deg", type=float, default=0.0)
    ap.add_argument("--vision_noise_mm", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--keep_others", action="store_true", help="deja las demas piezas en el tablero")
    ap.add_argument("--viewer", action="store_true", help="ventana interactiva de MuJoCo (necesita pantalla)")
    a = ap.parse_args()
    run(a)
