#!/usr/bin/env python3
"""Lectura en bloque (posicion, velocidad, carga, voltaje, temperatura, corriente) de las 5 juntas en un solo paquete,
con el SDK de Feetech que usa LeRobot. Ejecutado solo: mide la frecuencia alcanzable. NO escribe nada.
  python -I src/dinamica/bus_rapido.py"""
import time

import scservo_sdk as scs

IDS = [1, 2, 3, 4, 5]                      # pan, lift, elbow, wrist_flex, wrist_roll
INICIO, LARGO = 56, 15                     # 56 pos, 58 vel, 60 carga, 62 V, 63 temp, ..., 69 corriente


def con_signo(v, bit):
    return -(v & ((1 << bit) - 1)) if v & (1 << bit) else v


class Bus:
    def __init__(self, port="/dev/ttyACM0"):
        self.ph, self.pk = scs.PortHandler(port), scs.PacketHandler(0)
        if not (self.ph.openPort() and self.ph.setBaudRate(1_000_000)):
            raise SystemExit(f"no se pudo abrir {port}")
        self.gr = scs.GroupSyncRead(self.ph, self.pk, INICIO, LARGO)
        for i in IDS:
            self.gr.addParam(i)

    def leer(self):
        """-> lista por junta de (pos, vel, carga, volt_dV, temp_C, corriente_mA) o None si el paquete fallo."""
        if self.gr.txRxPacket() != scs.COMM_SUCCESS:
            return None
        out = []
        for i in IDS:
            if not self.gr.isAvailable(i, INICIO, LARGO):
                return None
            g = lambda a, n: self.gr.getData(i, a, n)
            out.append((con_signo(g(56, 2), 15), con_signo(g(58, 2), 15), con_signo(g(60, 2), 10), g(62, 1), g(63, 1), (g(69, 2) & 0x7FFF) * 6.5))
        return out

    def registro(self, i, addr, n=1):
        v, r, _ = (self.pk.read1ByteTxRx if n == 1 else self.pk.read2ByteTxRx)(self.ph, i, addr)
        return v if r == scs.COMM_SUCCESS else None

    def escribir(self, i, addr, n, v):
        """Escribe un registro y lo verifica."""
        for _ in range(5):
            (self.pk.write1ByteTxRx if n == 1 else self.pk.write2ByteTxRx)(self.ph, i, addr, int(v))
            if self.registro(i, addr, n) == int(v):
                return
            time.sleep(0.02)
        raise RuntimeError(f"no se pudo escribir el registro {addr}={v} en el servo {i}")

    def objetivo(self, raw):
        """Goal_Position de las 5 juntas en un solo paquete."""
        gw = scs.GroupSyncWrite(self.ph, self.pk, 42, 2)
        for i, v in zip(IDS, raw):
            v = int(round(v))
            gw.addParam(i, [v & 255, (v >> 8) & 255])
        gw.txPacket()

    def cerrar(self):
        self.ph.closePort()


if __name__ == "__main__":
    b = Bus()
    try:
        for nombre, addr, n in (("Return_Delay_Time", 7, 1), ("Acceleration", 41, 1), ("Goal_Velocity", 46, 2),
                                ("Maximum_Velocity_Limit", 84, 1), ("Maximum_Acceleration", 85, 1)):
            print(f"{nombre:24s}", [b.registro(i, addr, n) for i in IDS])
        t, fallos = [], 0
        for _ in range(600):
            t0 = time.perf_counter()
            if b.leer() is None:
                fallos += 1
            t.append(time.perf_counter() - t0)
        t.sort()
        print(f"lectura en bloque: mediana {t[300] * 1000:.2f} ms, p99 {t[593] * 1000:.2f} ms, max {t[-1] * 1000:.1f} ms | fallos {fallos}/600 | hasta ~{1 / t[593]:.0f} Hz")
        print("muestra:", b.leer()[1])
    finally:
        b.cerrar()
