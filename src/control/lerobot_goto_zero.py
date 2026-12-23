#!/usr/bin/env python3
"""Lleva las 5 juntas del brazo a 0.0 GRADOS LEROBOT (el gripper no se toca) para comparar con el modelo 3D.
EJECUTAR con el Python de LeRobot (no con el .venv del paquete):
  python control/lerobot_goto_zero.py
OJO: en modo degrees, 0.0 = CENTRO DEL RANGO GRABADO ((min+max)/2), NO la pose que sostuviste al pulsar ENTER en el paso 1.
Solo coinciden si los rangos grabados son simetricos respecto a esa pose. connect() ACTIVA el torque y reescribe PID/limites
(P=16, I=0, D=32; gripper Max_Torque_Limit=500). Sujeta el brazo; el movimiento es lento (max_relative_target + interpolacion).
"""
import time
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT, ROBOT_ID = "/dev/ttyACM0", "my_follower"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SECONDS, HZ = 6.0, 20

cfg = SO101FollowerConfig(port=PORT, id=ROBOT_ID, use_degrees=True,
                          max_relative_target=3.0,                 # grados maximos por orden: freno de seguridad
                          disable_torque_on_disconnect=False)      # al salir queda SOSTENIDO (no cae)
robot = SO101Follower(cfg)
robot.connect(calibrate=False)                                     # usa la calibracion guardada, no recalibra
try:
    obs = robot.get_observation()
    start = {j: obs[f"{j}.pos"] for j in ARM}
    print("Posicion actual (grados LeRobot):", {j: round(v, 1) for j, v in start.items()}, "| gripper:", round(obs["gripper.pos"], 1))
    if input("ENTER para ir a 0.0 en las 5 juntas (cualquier otra cosa cancela): ").strip():
        raise SystemExit("cancelado")
    n = int(SECONDS * HZ)
    for k in range(1, n + 1):
        s = k / n
        action = {f"{j}.pos": (1 - s) * start[j] for j in ARM}
        action["gripper.pos"] = obs["gripper.pos"]
        robot.send_action(action)
        time.sleep(1.0 / HZ)
    time.sleep(1.0)
    fin = robot.get_observation()
    print("Final (deberia ser ~0):", {j: round(fin[f"{j}.pos"], 2) for j in ARM})
    print("Compara con el modelo 3D. El brazo queda SOSTENIDO; apaga el torque con control/torque_off.py (sujetandolo).")
finally:
    robot.disconnect()
