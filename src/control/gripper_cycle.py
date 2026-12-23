#!/usr/bin/env python3
"""Abre y cierra SOLO el gripper (ID 6). El brazo (IDs 1-5) no se toca. Solo registros SRAM; sin EEPROM/firmware.
  PYTHONPATH=/dev/shm/so101-phase1-deps:/dev/shm/so101-phase0-deps python control/gripper_cycle.py [--cycles 1] [--hold_closed]
Valores verificados por el usuario: abierto raw 442, limite de cierre 3900, 600 cuentas/s, acc 12, limite de salida 250.
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mirror_raw_readonly import Bus

GID, OPEN, CLOSE, SPEED, ACC, TQ = 6, 460, 3900, 600, 12, 250     # OPEN con 18 cuentas de margen sobre 442
MAX_mA, MAX_T = 500, 55


def wr(b, a, v, n):
    f = b.pk.write2ByteTxRx if n == 2 else b.pk.write1ByteTxRx
    r = f(b.ph, GID, a, int(v))
    if r[-2] != 0 or r[-1] != 0: raise RuntimeError(f"fallo de escritura addr {a}: {r}")


def move(b, goal, tag):
    wr(b, 42, goal, 2)
    t0, last, still, bad = time.time(), None, 0, 0
    while time.time() - t0 < 8:
        pos, cur, tmp = b.r2(GID, 56), b.r2(GID, 69), b.r1(GID, 63)
        mA = (cur or 0) * 6.5
        bad = bad + 1 if (mA > MAX_mA or (tmp or 0) > MAX_T) else 0      # 3 lecturas malas seguidas (evita falsos por paquetes corruptos)
        if bad >= 3: raise RuntimeError(f"proteccion: {mA:.0f} mA, {tmp} C")
        if pos is not None and abs(pos - goal) < 15: break
        still = still + 1 if (last is not None and pos is not None and abs(pos - last) < 2) else 0
        if still > 10: print(f"  {tag}: se detuvo antes del objetivo (contacto/obstaculo) en raw {pos}"); break
        last = pos; time.sleep(0.05)
    print(f"  {tag}: objetivo {goal}, raw final {b.r2(GID,56)}, corriente {((b.r2(GID,69) or 0)*6.5):.0f} mA, temp {b.r1(GID,63)} C, {time.time()-t0:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--hold_closed", action="store_true", help="deja el gripper cerrado CON torque al terminar")
    ap.add_argument("--port", default="/dev/ttyACM0")
    a = ap.parse_args()
    b = Bus(a.port)
    try:
        if b.r2(GID, 56) is None: raise SystemExit("el servo 6 no responde")
        print("estado inicial: raw", b.r2(GID, 56), "torque", b.r1(GID, 40))
        wr(b, 41, ACC, 1); wr(b, 46, SPEED, 2); wr(b, 48, TQ, 2)
        wr(b, 42, b.r2(GID, 56), 2)          # objetivo = posicion actual antes de activar torque
        wr(b, 40, 1, 1)
        for c in range(a.cycles):
            print(f"ciclo {c+1}/{a.cycles}")
            move(b, OPEN, "abrir"); time.sleep(0.5)
            move(b, CLOSE, "cerrar"); time.sleep(0.5)
        if not a.hold_closed:
            wr(b, 40, 0, 1); print("torque del gripper APAGADO")
        else:
            print("gripper cerrado y sostenido (torque ON, limite 250)")
    except BaseException as e:
        print("!!! ERROR:", e, "-> dejo el torque del gripper como esta.")
        raise
    finally:
        b.close()


if __name__ == "__main__":
    main()
