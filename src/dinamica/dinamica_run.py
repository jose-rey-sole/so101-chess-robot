#!/usr/bin/env python3
"""Ejecuta trayectorias de excitacion a 100 Hz y registra orden, posicion, velocidad, carga y corriente. SIN --go no abre el puerto.
  python -I src/dinamica/dinamica_run.py lento [medio rapido validacion] [--go]
Parte de PLAY y vuelve a PLAY sosteniendo. Ante cualquier fallo o Ctrl+C: objetivo = posicion actual, sin soltar torque, y restaura registros."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
HZ = 100
IDS = [1, 2, 3, 4, 5]
P_GAN = [20, 32, 32, 32, 32]                       # como jugaba: P (D=32, I=0)
# (direccion, bytes, valor durante la prueba): P, D, I, par, aceleracion y velocidad internas del servo abiertas
REGISTROS = [(21, 1, None), (22, 1, 32), (23, 1, 0), (48, 2, 900), (41, 1, 254), (46, 2, 3000)]
MAX_MA, MAX_TEMP, MAX_CARGA = 1500, 55, 850        # mA, C, salida del controlador (de 1000)
ATRASO = dict(lento=100, medio=170, rapido=230, validacion=200)      # cuentas: 100 = 9 deg


class Vigilante:
    def __init__(self, max_atraso=100):
        self.n = dict(atraso=0, corriente=0, temperatura=0, bus=0, carga=0)
        self.max_atraso = max_atraso

    def revisar(self, lectura, objetivo):
        if lectura is None:
            self._cuenta("bus", True, 10, "el bus no responde")
            return
        self.n["bus"] = 0
        atraso = max(abs(o - l[0]) for o, l in zip(objetivo, lectura))
        self._cuenta("atraso", atraso > self.max_atraso, 5, f"atraso de {atraso:.0f} cuentas")
        self._cuenta("corriente", max(l[5] for l in lectura) > MAX_MA, 10, f"corriente {max(l[5] for l in lectura):.0f} mA")
        self._cuenta("carga", max(abs(l[2]) for l in lectura) > MAX_CARGA, 30, "motor saturado durante 0.3 s (atascado o chocando)")
        self._cuenta("temperatura", max(l[4] for l in lectura) > MAX_TEMP, 10, f"temperatura {max(l[4] for l in lectura)} C")

    def _cuenta(self, k, mal, limite, texto):
        self.n[k] = self.n[k] + 1 if mal else 0
        if self.n[k] >= limite:
            raise RuntimeError("guarda: " + texto)


def seguir(bus, ordenes, registro=None, reloj=time.perf_counter, dormir=time.sleep, max_atraso=100):
    v, t0 = Vigilante(max_atraso), reloj()
    for k, u in enumerate(ordenes):
        while reloj() - t0 < k / HZ:
            dormir(0.0005)
        bus.objetivo(u)
        ts = reloj() - t0
        lec = bus.leer()
        v.revisar(lec, u)
        if registro is not None and lec is not None:
            registro.append((ts, reloj() - t0, np.asarray(u, float), np.array(lec, float)))


def rampa(desde, hasta, vel=250.0):
    desde, hasta = np.asarray(desde, float), np.asarray(hasta, float)
    n = max(2, int(1.875 * np.abs(hasta - desde).max() / vel * HZ))
    s = np.linspace(0, 1, n)[:, None]
    return desde + s ** 3 * (10 - 15 * s + 6 * s * s) * (hasta - desde)


def ejecutar(bus, planes, salida_dir, reloj=time.perf_counter, dormir=time.sleep):
    pos = [l[0] for l in bus.leer()]
    play = planes[0][1]["play_raw"]
    if max(abs(a - b) for a, b in zip(pos, play)) > 100:
        raise SystemExit(f"El brazo no esta en PLAY (diferencia {[int(a - b) for a, b in zip(pos, play)]}). No muevo nada.")
    originales = {(i, a): bus.registro(i, a, n) for i in IDS for a, n, _ in REGISTROS}
    assert None not in originales.values(), "no pude leer los registros originales"
    movido = False
    try:
        for i, p in zip(IDS, P_GAN):
            bus.escribir(i, 55, 1, 1)                  # Lock=1: las ganancias no se graban en EEPROM
            for a, n, val in REGISTROS:
                bus.escribir(i, a, n, p if a == 21 else val)
        pos = [l[0] for l in bus.leer()]
        bus.objetivo(pos)                              # objetivo = donde esta, antes de habilitar torque
        for i in IDS:
            bus.escribir(i, 40, 1, 1)
        movido = True
        for nombre, plan in planes:
            raw = np.asarray(plan["raw"], float)
            seguir(bus, rampa(pos, raw[0]), reloj=reloj, dormir=dormir)
            dormir(1.0)
            reg = []
            try:
                seguir(bus, raw, reg, reloj=reloj, dormir=dormir, max_atraso=ATRASO[nombre])
            finally:
                if reg:
                    arch = salida_dir / f"dyn_{nombre}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
                    np.savez_compressed(arch, t_orden=[r[0] for r in reg], t_lectura=[r[1] for r in reg], orden=[r[2] for r in reg],
                                        lectura=[r[3] for r in reg], columnas="pos vel carga volt temp mA")
                    atraso = np.abs(np.array([r[2] - r[3][:, 0] for r in reg]))
                    carga = np.abs(np.array([r[3][:, 2] for r in reg]))
                    print(f"{nombre}: {len(reg)} muestras en {reg[-1][1]:.1f} s | atraso max (cuentas) {atraso.max(0).astype(int).tolist()} | "
                          f"carga max {carga.max(0).astype(int).tolist()} de 1000 | mA max {int(max(r[3][:, 5].max() for r in reg))} | temp {reg[-1][3][:, 4].astype(int).tolist()}")
            pos = raw[-1]
        seguir(bus, rampa(pos, play), reloj=reloj, dormir=dormir)
        print("Terminado en PLAY, sosteniendo.")
    except BaseException as e:
        if movido:
            lec = bus.leer()
            if lec:
                bus.objetivo([l[0] for l in lec])
        print("!!! DETENIDO:", repr(e), "-> el brazo queda sostenido donde esta")
        raise
    finally:
        for (i, a), val in originales.items():
            bus.escribir(i, a, dict((x, n) for x, n, _ in REGISTROS)[a], val)
        print("Registros originales restaurados.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("niveles", nargs="+", choices=["lento", "medio", "rapido", "validacion"])
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    planes = [(n, dict(np.load(AQUI / f"exc_{n}.npz"))) for n in a.niveles]
    if not a.go:
        print("COMPROBACION (sin abrir el puerto):", ", ".join(f"{n} {len(p['raw']) / HZ:.0f} s" for n, p in planes), "- anade --go")
        return
    from bus_rapido import Bus
    (AQUI / "datos").mkdir(exist_ok=True)
    bus = Bus()
    try:
        ejecutar(bus, planes, AQUI / "datos")
    finally:
        bus.cerrar()


if __name__ == "__main__":
    main()
