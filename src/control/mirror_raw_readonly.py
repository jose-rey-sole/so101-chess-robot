#!/usr/bin/env python3
"""Espejo pasivo SOLO LECTURA (fase 2): lee raw de los servos por el bus Feetech (sin LeRobot, sin escribir
nada, sin activar torque) y mueve el modelo MuJoCo. Mapeos PROVISIONALES (no validados fisicamente).

  PYTHONPATH=/dev/shm/so101-phase1-deps python control/mirror_raw_readonly.py [--print_only] [--csv out.csv]

Mientras corre: pulsa ENTER para guardar una instantanea (media de 20 lecturas) con etiqueta opcional
-> reports/phase2/snapshots.csv  (sirve para repetibilidad: misma pose, varias veces).
"""
import argparse, csv, json, sys, threading, time
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import load_config, HERE
from scservo_sdk import PortHandler, PacketHandler

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IDS = {"shoulder_pan": 1, "shoulder_lift": 2, "elbow_flex": 3, "wrist_flex": 4, "wrist_roll": 5, "gripper": 6}
CAL = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json"
G_REF = 3917.8   # modelo del usuario: g_rad = (3917.8 - raw) * 2*pi/4096


class Bus:
    """Lectura pura: ping/read. Ninguna funcion de escritura."""
    def __init__(self, port, baud=1000000):
        self.ph, self.pk = PortHandler(port), PacketHandler(0)
        if not (self.ph.openPort() and self.ph.setBaudRate(baud)):
            raise SystemExit(f"no se pudo abrir {port}")

    def r2(self, i, addr):
        v, r, _ = self.pk.read2ByteTxRx(self.ph, i, addr)
        return v if r == 0 else None

    def r1(self, i, addr):
        v, r, _ = self.pk.read1ByteTxRx(self.ph, i, addr)
        return v if r == 0 else None

    def raw(self):
        return {n: self.r2(i, 56) for n, i in IDS.items()}

    def homing(self, i):  # reg 31, signo-magnitud bit 11
        v = self.r2(i, 31)
        return None if v is None else (-(v & 0x7FF) if v & 0x800 else v & 0x7FF)

    def torque(self, i):
        return self.r1(i, 40)

    def close(self):
        self.ph.closePort()


def to_model(raw, cfg, cal):
    """raw -> q modelo (5 brazo + gripper). Misma formula que LeRobot degrees y config.yaml (PROVISIONAL)."""
    jm = cfg["real_robot"]["joint_map"]
    q = np.zeros(6)
    for k, n in enumerate(ARM):
        r = raw[n]
        deg = (r - 2048) * 360.0 / 4096              # calibracion LeRobot 2026-11-13: el homing deja la pose READY en raw 2048; 4096 cuentas/vuelta
        q[k] = jm[n]["sign"] * np.radians(deg) + jm[n]["offset_rad"]
    q[5] = (G_REF - raw["gripper"]) * 2 * np.pi / 4096
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--print_only", action="store_true")
    ap.add_argument("--hz", type=float, default=30)
    ap.add_argument("--csv", default=None, help="log continuo de raw (opcional)")
    ap.add_argument("--seconds", type=float, default=0, help="0 = hasta cerrar/Ctrl+C")
    a = ap.parse_args()
    cfg = load_config()
    cal = json.loads(CAL.read_text())
    bus = Bus(a.port or cfg["real_robot"]["port"])

    # --- comprobaciones de seguridad y consistencia (solo lectura)
    for n, i in IDS.items():
        t = bus.torque(i)
        if t != 0:
            bus.close()
            raise SystemExit(f"{n} (ID {i}) tiene torque={t}. Aborto: el espejo pasivo exige torque apagado.")
        h, hf = bus.homing(i), cal[n]["homing_offset"]
        print(f"{n:14s} ID{i} homing servo={h}  archivo={hf}  {'OK' if h == hf else '<-- NO COINCIDE'}")

    model = mujoco.MjModel.from_xml_path(str(HERE / cfg["model"]["scene_xml"]))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    adr = {n: model.jnt_qposadr[model.joint(n).id] for n in ARM + ["gripper", "jaw_1_slide", "jaw_2_slide"]}
    lo = {n: model.jnt_range[model.joint(n).id, 0] for n in ARM}
    hi = {n: model.jnt_range[model.joint(n).id, 1] for n in ARM}
    gmax = model.jnt_range[model.joint("gripper").id, 1]
    R = 0.0072

    snaps = Path(HERE / "reports/phase2"); snaps.mkdir(parents=True, exist_ok=True)
    snap_req = []
    def _stdin():
        for line in sys.stdin:
            snap_req.append(line.strip())
    threading.Thread(target=_stdin, daemon=True).start()

    wr = None
    if a.csv:
        f = open(a.csv, "w", newline=""); wr = csv.writer(f)
        wr.writerow(["t"] + list(IDS))
    viewer = None
    if not a.print_only:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(model, data)
    print("Torque apagado. Mueve el brazo a mano. ENTER = instantanea. Ctrl+C = salir.")
    t0, last = time.time(), 0
    buf = []
    try:
        while (viewer is None or viewer.is_running()) and (not a.seconds or time.time() - t0 < a.seconds):
            raw = bus.raw()
            if any(v is None for v in raw.values()):
                continue
            buf = (buf + [raw])[-20:]
            if wr: wr.writerow([round(time.time() - t0, 3)] + [raw[n] for n in IDS])
            q = to_model(raw, cfg, cal)
            warn = []
            for k, n in enumerate(ARM):
                v = (q[k] + np.pi) % (2 * np.pi) - np.pi if n == "wrist_roll" else q[k]
                if not lo[n] <= v <= hi[n]:
                    warn.append(n)
                # roll: sin recorte (girar +180 y -180 es la misma pose; recortar provocaba saltos). Resto: recorte a Fusion.
                data.qpos[adr[n]] = v if n == "wrist_roll" else np.clip(v, lo[n], hi[n])
            g = float(np.clip(q[5], 0, gmax))
            data.qpos[adr["gripper"]] = g
            data.qpos[adr["jaw_1_slide"]] = data.qpos[adr["jaw_2_slide"]] = 0.04 + R * (g - gmax)
            mujoco.mj_forward(model, data)
            if viewer is not None:
                viewer.sync()
            if snap_req and len(buf) >= 20:
                label = snap_req.pop(0)
                mean = {n: float(np.mean([b[n] for b in buf])) for n in IDS}
                p = snaps / "snapshots.csv"; new = not p.exists()
                with open(p, "a", newline="") as sf:
                    w = csv.writer(sf)
                    if new: w.writerow(["time", "label"] + list(IDS))
                    w.writerow([time.strftime("%H:%M:%S"), label] + [round(mean[n], 1) for n in IDS])
                print(f"  >> instantanea '{label}': {({n: round(v, 1) for n, v in mean.items()})}")
            if time.time() - last > (0.5 if a.print_only else 1.0):
                last = time.time()
                print("raw", [raw[n] for n in IDS], "| q(deg)", np.round(np.degrees(q[:5]), 1), "| g(rad)", round(q[5], 2),
                      "| TCP(mm)", np.round(data.site_xpos[model.site('tcp').id] * 1000, 1),
                      ("| FUERA RANGO FUSION: " + ",".join(warn)) if warn else "")
            time.sleep(1.0 / a.hz)
    except KeyboardInterrupt:
        pass
    finally:
        bus.close()


if __name__ == "__main__":
    main()
