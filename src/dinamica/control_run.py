#!/usr/bin/env python3
"""Ejecuta el recorrido de prueba en el robot con un controlador, a 100 Hz. SIN --go no abre el puerto.
  python -I src/dinamica/control_run.py ik dinv adapt [--peso_g 0] [--go]
Parte de PLAY y vuelve a PLAY sosteniendo. Ante fallo o Ctrl+C: objetivo = posicion actual, sin soltar torque, y restaura registros."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from dinamica_run import IDS, P_GAN, REGISTROS, Vigilante, rampa, seguir      # noqa: E402
from ley import DT, Control                                                   # noqa: E402

CFG_Q = np.array([0.0, 90.0, -90.0, 0.0, 0.0])
a_rad = lambda raw: np.radians((np.asarray(raw, float) - 2048) * 360 / 4096 + CFG_Q)
a_raw = lambda q: (np.degrees(q) - CFG_Q) * 4096 / 360 + 2048
MAX_DESVIO = np.radians(10.0)                   # la orden nunca se aleja mas de esto de la referencia
MAX_SEGUIMIENTO = np.radians(12.0)              # si el brazo se aleja mas de esto de la referencia, parar


def correr(bus, ref, ctrl, reloj, dormir):
    n = len(ref["q"])
    vig, log = Vigilante(200), []
    lec = bus.leer()
    t0 = reloj()
    mal = 0
    for k in range(n):
        while reloj() - t0 < k * DT:
            dormir(0.0005)
        nueva = bus.leer()
        lec = nueva or lec
        qm = a_rad([l[0] for l in lec])
        u = np.clip(ctrl.paso(k, qm), ref["q"][k] - MAX_DESVIO, ref["q"][k] + MAX_DESVIO)
        raw = np.round(a_raw(u))
        bus.objetivo(raw)
        vig.revisar(nueva, raw)
        mal = mal + 1 if np.abs(qm - ref["q"][k]).max() > MAX_SEGUIMIENTO else 0
        if mal >= 10:
            raise RuntimeError("guarda: el brazo se aleja de la referencia")
        log.append((reloj() - t0, k, raw, np.array(lec, float), ctrl.theta.copy()))
    return log


def guardar(log, nombre):
    np.savez_compressed(nombre, t=[l[0] for l in log], k=[l[1] for l in log], orden=[l[2] for l in log], lectura=[l[3] for l in log], theta=[l[4] for l in log])


def ejecutar(bus, ref, tipos, ganancias, peso_g, salida, reloj=time.perf_counter, dormir=time.sleep):
    pos = [l[0] for l in bus.leer()]
    play = ref["play_raw"]
    if max(abs(a - b) for a, b in zip(pos, play)) > 100:
        raise SystemExit(f"El brazo no esta en PLAY (diferencia {[int(a - b) for a, b in zip(pos, play)]}). No muevo nada.")
    originales = {(i, a): bus.registro(i, a, n) for i in IDS for a, n, _ in REGISTROS}
    assert None not in originales.values()
    movido = False
    try:
        for i, p in zip(IDS, P_GAN):
            bus.escribir(i, 55, 1, 1)
            for a, n, val in REGISTROS:
                bus.escribir(i, a, n, p if a == 21 else val)
        pos = [l[0] for l in bus.leer()]
        bus.objetivo(pos)
        for i in IDS:
            bus.escribir(i, 40, 1, 1)
        movido = True
        for tipo in tipos:
            ctrl = Control(tipo, ref, ganancias)
            inicio = np.round(a_raw(ref["q"][0] if tipo == "ik" else ref["uff"][0]))
            seguir(bus, rampa([l[0] for l in bus.leer()], inicio), reloj=reloj, dormir=dormir, max_atraso=150)
            dormir(1.0)
            log = correr(bus, ref, ctrl, reloj, dormir)
            arch = salida / f"ctrl_{tipo}_{peso_g:.0f}g_{time.strftime('%Y%m%d_%H%M%S')}.npz"
            guardar(log, arch)
            temp = max(l[4] for l in log[-1][3])
            print(f"{tipo:6s}: {len(log)} ciclos en {log[-1][0]:.1f} s | temp max {temp:.0f} C" + (f" | carga estimada {ctrl.theta[0] * 1000:.0f} g" if tipo == "adapt" else ""), flush=True)
        seguir(bus, rampa([l[0] for l in bus.leer()], play), reloj=reloj, dormir=dormir, max_atraso=150)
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
    ap.add_argument("tipos", nargs="+", choices=["ik", "dinv", "adapt", "suaveA", "suaveB"])
    ap.add_argument("--peso_g", type=float, default=0.0, help="solo para etiquetar los datos; los controladores NO lo conocen")
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    ref = dict(np.load(AQUI / "ctrl_prueba.npz"))
    gan = json.loads((AQUI / "controladores_sim.json").read_text())["ganancias"]
    if not a.go:
        desv = np.degrees(np.abs(ref["uff"] - ref["q"]).max(0))
        print(f"COMPROBACION: {len(a.tipos)} pasadas de {len(ref['q']) * DT:.0f} s | la orden anticipada se separa de la referencia hasta {np.round(desv, 1).tolist()} deg - anade --go")
        return
    from bus_rapido import Bus
    (AQUI / "datos").mkdir(exist_ok=True)
    bus = Bus()
    try:
        ejecutar(bus, ref, a.tipos, gan, a.peso_g, AQUI / "datos")
    finally:
        bus.cerrar()


if __name__ == "__main__":
    main()
