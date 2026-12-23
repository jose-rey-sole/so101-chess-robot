#!/usr/bin/env python3
"""COMPLETA la calibracion de LeRobot que se interrumpio (el gripper no se puede barrer a mano -> ValueError min==max).

Situacion de partida (2026-11-13 02:23): set_half_turn_homings() YA escribio los homings de los 6 servos en la pose ready y se
reseteo min/max a 0..4095, pero record_ranges_of_motion() fallo antes de guardar nada. Este script termina el trabajo con la misma
rutina de LeRobot (bus.write_calibration) y guarda ~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json.

  # SOLO LECTURA (por defecto): muestra el estado actual de los servos y el plan, sin escribir NADA
  python control/finish_lerobot_calibration.py
  # ESCRIBE (homing + limites de posicion, registros de configuracion; NO firmware): pide teclear ESCRIBIR
  python control/finish_lerobot_calibration.py --apply

Valores:
  juntas 1-4 : rangos grabados por el usuario en la calibracion interrumpida (tabla impresa por lerobot-calibrate), homing = el actual
  wrist_roll : vuelta completa 0..4095 (como LeRobot), homing = el actual (en la pose q=0 lee ~2048)
  gripper    : se RESTAURA su homing -1495 y sus limites 442..3900 (valores del usuario, verificados; no se puede barrer a mano)
"""
import argparse, json, sys
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.motors.motors_bus import MotorCalibration

PORT, ROBOT_ID = "/dev/ttyACM0", "my_follower"
RANGES = {                      # (min, max) en las coordenadas NUEVAS (homings actuales)
    "shoulder_pan": (766, 3471),
    "shoulder_lift": (766, 3275),
    "elbow_flex": (871, 3101),
    "wrist_flex": (811, 3227),
    "wrist_roll": (0, 4095),
    "gripper": (442, 3900),
}
GRIPPER_HOMING = -1495          # restaura el homing previo: sus raw 442 / 3954 / 3900 vuelven a ser validos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="escribe en los servos y guarda el JSON (pide confirmacion)")
    a = ap.parse_args()

    robot = SO101Follower(SO101FollowerConfig(port=PORT, id=ROBOT_ID, use_degrees=True))
    bus = robot.bus
    bus.connect()                                        # solo ping/lecturas; NO llama a configure() ni activa torque
    try:
        now = bus.read_calibration()                     # homing y limites actuales de cada servo
        pos = bus.sync_read("Present_Position", normalize=False)
        torque = {m: bus.read("Torque_Enable", m, normalize=False) for m in bus.motors}
        if any(torque.values()):
            raise SystemExit(f"Hay servos con torque activo: {torque}. Apagalo (control/torque_off.py) y repite.")

        plan = {}
        for m, motor in bus.motors.items():
            lo, hi = RANGES[m]
            homing = GRIPPER_HOMING if m == "gripper" else now[m].homing_offset
            plan[m] = MotorCalibration(id=motor.id, drive_mode=0, homing_offset=int(homing), range_min=lo, range_max=hi)

        # ---- comprobaciones previas
        problems = []
        for m, c in plan.items():
            if not (c.range_min < c.range_max): problems.append(f"{m}: min >= max")
            if abs(c.homing_offset) > 2047: problems.append(f"{m}: homing {c.homing_offset} fuera de +-2047")
            # posicion esperada tras el cambio de homing (solo el gripper cambia): raw_nuevo = raw_actual - (homing_nuevo - homing_actual)
            p = pos[m] - (c.homing_offset - now[m].homing_offset)
            p %= 4096
            if not (c.range_min <= p <= c.range_max): problems.append(f"{m}: posicion {p} FUERA de {c.range_min}..{c.range_max}")

        print(f"{'junta':14s} {'homing ahora':>12s} {'-> nuevo':>9s} | {'limites ahora':>14s} {'-> nuevos':>14s} | raw ahora -> raw esperado")
        for m, c in plan.items():
            p = (pos[m] - (c.homing_offset - now[m].homing_offset)) % 4096
            print(f"{m:14s} {now[m].homing_offset:12d} {c.homing_offset:9d} | {now[m].range_min:6d}-{now[m].range_max:<6d} {c.range_min:6d}-{c.range_max:<6d} | {pos[m]:5d} -> {p:5d}")
        if problems:
            print("\nPROBLEMAS (no se escribe):", *problems, sep="\n  - "); sys.exit(1)
        print("\nComprobaciones OK.")
        if not a.apply:
            print("MODO LECTURA: no se ha escrito nada. Para aplicar: --apply"); return

        if input("\nEscribe ESCRIBIR para grabar homing y limites en los servos y guardar el JSON: ").strip() != "ESCRIBIR":
            raise SystemExit("cancelado")
        bus.disable_torque()                              # Torque_Enable=0 y Lock=0 (permite escribir la EEPROM de configuracion)
        bus.write_calibration(plan)                       # la misma rutina de LeRobot
        for m in bus.motors: bus.write("Lock", m, 1, normalize=False)
        back = bus.read_calibration()                     # releer y comparar
        bad = [m for m, c in plan.items() if (back[m].homing_offset, back[m].range_min, back[m].range_max) != (c.homing_offset, c.range_min, c.range_max)]
        print("Verificacion tras escribir:", "OK, coincide todo" if not bad else f"DIFIEREN: {bad}")
        if bad: sys.exit(2)
        robot.calibration = plan
        robot._save_calibration()
        print("Guardado:", robot.calibration_fpath)
        print("raw tras el cambio:", bus.sync_read("Present_Position", normalize=False))
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
