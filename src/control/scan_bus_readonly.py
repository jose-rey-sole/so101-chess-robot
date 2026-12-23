"""Escaneo de bus Feetech SOLO LECTURA (fase 1): ping + lectura de registros. No escribe nada.
Uso: PYTHONPATH=/dev/shm/so101-phase1-deps python control/scan_bus_readonly.py [--port /dev/ttyACM0] [--baud 1000000]
"""
import argparse
from scservo_sdk import PortHandler, PacketHandler

# registros STS3215 (direccion, bytes)
REGS = {"model": (3, 2), "torque_en": (40, 1), "pos_raw": (56, 2), "volt_dV": (62, 1),
        "temp_C": (63, 1), "current_mA": (69, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=1000000)
    ap.add_argument("--max_id", type=int, default=12)
    a = ap.parse_args()
    ph, pk = PortHandler(a.port), PacketHandler(0)
    if not ph.openPort() or not ph.setBaudRate(a.baud):
        raise SystemExit(f"no se pudo abrir {a.port} a {a.baud}")
    found = []
    for i in range(1, a.max_id + 1):
        _, res, _ = pk.ping(ph, i)
        if res == 0:
            found.append(i)
            row = {}
            for k, (addr, n) in REGS.items():
                fn = pk.read2ByteTxRx if n == 2 else pk.read1ByteTxRx
                v, r, _ = fn(ph, i, addr)
                row[k] = v if r == 0 else None
            print(f"ID {i}: {row}")
    ph.closePort()
    print("IDs encontrados:", found)


if __name__ == "__main__":
    main()
