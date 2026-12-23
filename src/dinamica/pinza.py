#!/usr/bin/env python3
"""Pinza Robonine con par limitado, via LeRobot. El brazo no se mueve.
  python -I src/dinamica/pinza.py abrir [--mm 60]
  python -I src/dinamica/pinza.py cerrar        # hasta sentir contacto"""
import argparse
import math
import time

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

PAR = 150                      # 15 % del maximo: aprieta de sobra para 150 g sin aplastar
PASO = 10                      # cuentas por ciclo (~6 mm/s)
MARGEN_MA, MARGEN_ATRASO = 40, 30      # contacto: corriente o atraso por encima de lo medido en vacio
PRECARGA = 35                  # cuentas mas alla del punto de contacto, para que no se suelte


def cuentas(apertura_mm):      # apertura = 0.8 + 14.4*g mm ; raw = 3917.8 - g*4096/(2 pi)
    g = (apertura_mm - 0.8) / 14.4
    return int(round(min(3900, max(442, 3917.8 - g * 4096 / (2 * math.pi)))))


def apertura(raw):
    return 0.8 + 14.4 * (3917.8 - raw) * 2 * math.pi / 4096


def mover(bus, destino):
    leer = lambda r: bus.sync_read(r, ["gripper"], normalize=False, num_retry=5)["gripper"]
    escribir = lambda r, v: bus.write(r, "gripper", int(v), normalize=False, num_retry=5)
    inicio = leer("Present_Position")
    escribir("Torque_Limit", PAR)
    escribir("Goal_Position", inicio)          # antes de habilitar el torque
    escribir("Torque_Enable", 1)
    n = max(2, int(abs(destino - inicio) / 30))
    for k in range(1, n + 1):
        escribir("Goal_Position", inicio + (destino - inicio) * k / n)
        time.sleep(0.033)
    time.sleep(0.8)
    return leer("Present_Position"), leer("Present_Temperature")


def cerrar_hasta_contacto(bus, dormir=time.sleep):
    leer = lambda r: bus.sync_read(r, ["gripper"], normalize=False, num_retry=5)["gripper"]
    escribir = lambda r, v: bus.write(r, "gripper", int(v), normalize=False, num_retry=5)
    objetivo = leer("Present_Position")
    escribir("Torque_Limit", PAR)
    escribir("Goal_Position", objetivo)
    escribir("Torque_Enable", 1)
    vacio, seguidas, k = [], 0, 0
    while objetivo < 3900:
        objetivo = min(3900, objetivo + PASO)
        escribir("Goal_Position", objetivo)
        dormir(0.04)
        pos, ma = leer("Present_Position"), (leer("Present_Current") & 0x7FFF) * 6.5
        k += 1
        if 5 < k <= 20:                       # linea base mientras aun no toca
            vacio.append((ma, objetivo - pos))
        if k <= 20:
            base_ma, base_atraso = (max(v[0] for v in vacio), max(v[1] for v in vacio)) if vacio else (0, 0)
            if objetivo - pos <= 80:          # un objeto ya tocando desde el principio no debe quedar oculto
                continue
            base_ma, base_atraso = 0, 20
        toca = ma > base_ma + MARGEN_MA or objetivo - pos > base_atraso + MARGEN_ATRASO
        seguidas = seguidas + 1 if toca else 0
        if seguidas >= 2:
            escribir("Goal_Position", min(3900, pos + PRECARGA))
            dormir(0.5)
            return dict(contacto=True, pos=leer("Present_Position"), ma=ma, base_ma=base_ma, temp=leer("Present_Temperature"))
    return dict(contacto=False, pos=leer("Present_Position"), ma=0, base_ma=0, temp=leer("Present_Temperature"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("accion", choices=["abrir", "cerrar"])
    ap.add_argument("--mm", type=float, default=60.0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    a = ap.parse_args()
    bus = FeetechMotorsBus(port=a.port, motors={"gripper": Motor(6, "sts3215", MotorNormMode.DEGREES)})
    bus.connect()
    try:
        if a.accion == "abrir":
            pos, temp = mover(bus, cuentas(a.mm))
            print(f"apertura {apertura(pos):.1f} mm, {temp} C")
        else:
            r = cerrar_hasta_contacto(bus)
            if r["contacto"]:
                print(f"CONTACTO: apertura {apertura(r['pos']):.1f} mm, {r['ma']:.0f} mA (en vacio {r['base_ma']:.0f}), {r['temp']} C. Sujetando.")
            else:
                print("!!! Cerro del todo sin sentir contacto: NO hay objeto sujeto")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
