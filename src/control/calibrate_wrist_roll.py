#!/usr/bin/env python3
"""Cero y signo de wrist_roll a partir de poses de referencia FISICAS (sin topes, sin tanteo, sin mover el robot).

Modelo:  q_modelo = sign * servo_deg + offset        (circular, mod 360)

Poses de referencia (brazo en la pose 'ready' del modelo: pan 0, lift 90, elbow -90, flex 0 -> antebrazo y
pinza horizontales apuntando al tablero; el eje del roll queda horizontal). Mirando desde la BASE hacia el tablero
(+X = derecha, +Z = arriba):
    q_modelo =   0 deg : camara ARRIBA, dedos en horizontal (jaw_1 a la izquierda, jaw_2 a la derecha)
    q_modelo = +90 deg : la parte de arriba de la camara apunta a la IZQUIERDA; la linea de dedos queda VERTICAL
    q_modelo = -90 deg : la parte de arriba de la camara apunta a la DERECHA;   la linea de dedos queda VERTICAL
(+q = la tapa de la camara va hacia la izquierda del tablero, visto desde la base. No uses horario/antihorario.)
Materializa cada pose con una plomada / nivel de burbuja o inclinometro (precision ~0.5 deg), con torque APAGADO.

Uso:
    python calibrate_wrist_roll.py --live                              # lee el servo real; Enter en cada pose
    python calibrate_wrist_roll.py --readings "0:175.6,90:-94.5,-90:85.5"   # offline: q_modelo_deg:servo_deg
"""
import argparse
import sys
from pathlib import Path
import numpy as np

FUSION_RANGE_DEG = (-157.4, 162.6)   # limites de Fusion (NO son necesariamente topes fisicos)


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def circ_mean(a_deg):
    a = np.radians(a_deg)
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))


def fit(q_deg, servo_deg):
    q, s = np.asarray(q_deg, float), np.asarray(servo_deg, float)
    res = {}
    for sign in (+1, -1):
        off = circ_mean(q - sign * s)
        r = wrap180(q - sign * s - off)
        res[sign] = (off, r, float(np.sqrt((r ** 2).mean())))
    return res


def report(q_deg, servo_deg):
    q_deg = np.asarray(q_deg, float)
    if np.ptp(wrap180(q_deg - q_deg[0])) < 30:
        print("!! Necesitas al menos 2 poses separadas >= 30 deg (recomendado 0, +90, -90) para fijar el SIGNO.")
    res = fit(q_deg, servo_deg)
    best = min(res, key=lambda k: res[k][2])
    other = -best
    print("\nAjuste (q_modelo = sign*servo + offset):")
    for sg in (+1, -1):
        off, r, rms = res[sg]
        tag = "  <-- MEJOR" if sg == best else ""
        print(f"  sign={sg:+d}: offset={off:8.2f} deg ({np.radians(off):8.5f} rad)  rms={rms:5.2f} deg  residuos={np.round(r, 2)}{tag}")
    off, r, rms = res[best]
    if res[other][2] < 3 * max(rms, 0.3):
        print("!! Signo AMBIGUO: los dos signos ajustan casi igual. Repite con poses +90/-90 bien materializadas.")
    if rms > 2.0:
        print(f"!! rms={rms:.1f} deg > 2 deg: alguna pose esta mal materializada (o hay holgura/escala distinta). No uses este offset.")
    # donde cae la costura del encoder (servo = +-180) en el marco del modelo
    seam = wrap180(best * 180.0 + off)
    lo, hi = FUSION_RANGE_DEG
    inside = lo <= seam <= hi or lo <= wrap180(seam + 360) <= hi
    print(f"\nCostura del encoder (servo=+-180) cae en q_modelo = {seam:.1f} deg "
          f"-> {'DENTRO del rango de Fusion: PELIGRO, un comando que la cruce hace girar al servo la vuelta larga' if inside else 'fuera del rango de Fusion (bien)'}")
    s0 = wrap180(best * (0 - off))
    print(f"Servo en q_modelo=0: {s0:.1f} deg  (si |servo|>150 el cero del modelo esta pegado a la costura)")
    print("\nPara config.yaml (equivalente mod 360; wrap_center_rad = punto medio de Fusion):")
    print(f"  wrist_roll: {{sign: {best}, offset_rad: {np.radians(wrap180(off)):.5f}, wrap_center_rad: 0.04538}}")
    return best, off


def read_live(n=30, hz=30.0):
    import time
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from so101_kin import load_config
    from robot_io import LeRobotIO
    io = LeRobotIO(load_config())
    io.disable_torque()
    print("Torque DESACTIVADO. No se manda ningun movimiento.")
    poses = [0, 90, -90, 45, -45]
    q, s = [], []
    try:
        for qd in poses:
            ans = input(f"\nPon la pinza en q_modelo={qd:+d} deg (plomada/nivel) y pulsa Enter [s = saltar, f = terminar]: ").strip().lower()
            if ans == "f":
                break
            if ans == "s":
                continue
            vals = []
            for _ in range(n):
                vals.append(float(io.robot.get_observation()["wrist_roll.pos"]))
                time.sleep(1 / hz)
            m = circ_mean(vals)
            print(f"  servo = {m:.2f} deg  (dispersion {np.std(wrap180(np.array(vals) - m)):.2f} deg)")
            q.append(qd)
            s.append(m)
    finally:
        io.close()
    return q, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--readings", type=str, help='"q_modelo_deg:servo_deg,..."')
    a = ap.parse_args()
    if a.readings:
        pairs = [p.split(":") for p in a.readings.split(",")]
        q = [float(x) for x, _ in pairs]
        s = [float(y) for _, y in pairs]
    elif a.live:
        q, s = read_live()
    else:
        ap.error("usa --live o --readings")
    if len(q) < 2:
        sys.exit("Faltan poses.")
    report(q, s)


if __name__ == "__main__":
    main()
