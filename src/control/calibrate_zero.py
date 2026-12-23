#!/usr/bin/env python3
"""Calcula los offsets modelo<->servo poniendo el brazo real en una pose CONOCIDA del modelo.

Pose recomendada ("ready" del MJCF): brazo superior VERTICAL, antebrazo HORIZONTAL apuntando al frente,
muneca recta, gripper alineado con el antebrazo, pan centrado.  En q_modelo:
    pan=0, lift=+90 deg (1.5708), elbow=-90 deg (-1.5708), wrist_flex=0, wrist_roll=0

Pasos:
  1. Deja el brazo en esa pose A MANO (torque desactivado) usando una escuadra/nivel.
  2. python calibrate_zero.py            (lee los grados de LeRobot y calcula offset_rad)
  3. Copia el bloque YAML impreso en config.yaml -> real_robot.joint_map
Los 'sign' NO se calculan aqui: verificalos con mirror_real_to_sim.py.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import load_config
from robot_io import LeRobotIO, ARM

READY = dict(shoulder_pan=0.0, shoulder_lift=np.pi / 2, elbow_flex=-np.pi / 2, wrist_flex=0.0, wrist_roll=0.0)


def main():
    cfg = load_config()
    io = LeRobotIO(cfg)
    io.disable_torque()
    input("Pon el brazo en la pose READY a mano y pulsa Enter... ")
    obs = io.robot.get_observation()
    jm = cfg["real_robot"]["joint_map"]
    print("\nreal_robot:\n  joint_map:")
    for n in ARM:
        deg = obs[f"{n}.pos"]
        sign = jm[n]["sign"]
        off = READY[n] - sign * np.deg2rad(deg)
        print(f"    {n}: {{sign: {sign}, offset_rad: {off:.4f}}}    # lectura {deg:.2f} deg")
    io.close()


if __name__ == "__main__":
    main()
