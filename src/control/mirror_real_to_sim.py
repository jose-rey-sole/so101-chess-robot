#!/usr/bin/env python3
"""GEMELO DIGITAL pasivo: lee los encoders del SO-101 real (con el torque DESACTIVADO) y mueve el modelo MuJoCo igual.

Uso (PASO 1 obligatorio antes de mandar movimientos al robot real):
    python mirror_real_to_sim.py                 # usa config.yaml -> real_robot
    python mirror_real_to_sim.py --print_only    # sin ventana: solo imprime q en grados (modelo y servo)

Mueve cada articulacion A MANO y comprueba en la ventana:
  * el sentido de giro es el mismo?      -> si no, cambia  sign: -1  de esa junta en config.yaml
  * el cero coincide?                    -> si hay un desfase, ajusta offset_rad (o usa calibrate_zero.py)
  * el gripper abre/cierra igual?        -> ajusta real_robot.gripper.model_range_rad
"""
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import load_config, HERE
from robot_io import LeRobotIO, ARM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print_only", action="store_true")
    ap.add_argument("--hz", type=float, default=30)
    a = ap.parse_args()
    cfg = load_config()
    io = LeRobotIO(cfg)
    io.disable_torque()
    print("Torque DESACTIVADO: mueve el brazo a mano. Ctrl+C para salir.")
    model = mujoco.MjModel.from_xml_path(str(HERE / cfg["model"]["scene_xml"]))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    adr = {n: model.jnt_qposadr[model.joint(n).id] for n in ARM + ["gripper", "jaw_1_slide", "jaw_2_slide"]}
    R = 0.0072
    gmax = model.jnt_range[model.joint("gripper").id, 1]
    viewer = None
    if not a.print_only:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(model, data)
    try:
        while viewer is None or viewer.is_running():
            q = io.read_q()
            for n, v in zip(ARM, q[:5]):
                data.qpos[adr[n]] = v
            g = float(np.clip(q[5], 0, gmax))
            data.qpos[adr["gripper"]] = g
            data.qpos[adr["jaw_1_slide"]] = data.qpos[adr["jaw_2_slide"]] = 0.04 + R * (g - gmax)
            mujoco.mj_forward(model, data)
            if viewer is not None:
                viewer.sync()
            else:
                print("q_modelo(deg):", np.round(np.degrees(q[:5]), 1), " gripper(rad):", round(float(q[5]), 2),
                      " TCP(mm):", np.round(data.site_xpos[model.site('tcp').id] * 1000, 1))
            time.sleep(1.0 / a.hz)
    except KeyboardInterrupt:
        pass
    finally:
        io.close()


if __name__ == "__main__":
    main()
