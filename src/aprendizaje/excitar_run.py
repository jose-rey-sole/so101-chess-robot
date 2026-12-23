#!/usr/bin/env python3
"""Ejecuta una postura de la prueba de medicion: ir desde PARK, sacudir las juntas de a una, volver. SIN realimentacion:
la orden es solo el plan + lo que dice el modelo dinamico, mas la excitacion (asi los datos no llevan la reaccion del control).
  OMP_NUM_THREADS=1 /usr/bin/python3 excitar_run.py plan.npz carpeta [--gemelo]      sin --gemelo MUEVE EL ROBOT.
Si una junta se sacude demasiado, la excitacion se apaga suave y sigue con la siguiente."""
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "calibrado"), str(Path(__file__).resolve().parents[1] / "dinamica")]
import curso as K                                       # noqa: E402
import curso_run as R                                   # noqa: E402
import suave                                            # noqa: E402
from control_run import a_rad, a_raw                    # noqa: E402
from dinamica_run import IDS, Vigilante, rampa, seguir  # noqa: E402

TOPE_VIB, TOPE_VIAJE, TOPE_LEJOS, TOPE_TEMP = np.radians(2.0), np.radians(1.0), np.radians(9.0), 50


def main():
    d = np.load(sys.argv[1]); carpeta = Path(sys.argv[2]); carpeta.mkdir(parents=True, exist_ok=True)
    q, exc, seg = d["q"], d["exc"], d["seg"]
    R.P_GAN = [10, 32, 32, 32, 32]
    suave.instalar()                                    # mismos ajustes de servo y modelo que al jugar
    ref = K.preparar(q)
    ctrl = suave.SinLazo(ref); ctrl.reposo = lambda *_: np.zeros(5)
    reloj, dormir = time.perf_counter, time.sleep
    if "--gemelo" in sys.argv:
        sys.path.insert(0, str(AQUI / "gemelo"))
        from brazo_gemelo import BrazoGemelo
        bus = BrazoGemelo(d["play_raw"]); reloj, dormir = bus.reloj, bus.dormir
    else:
        from bus_rapido import Bus
        bus = Bus()
    log, apagados, estado, movido = [], {}, "completa", False
    originales = {}
    try:
        pos = [l[0] for l in bus.leer()]
        if max(abs(a - b) for a, b in zip(pos, d["play_raw"])) > 100:
            raise SystemExit(f"El brazo no esta en PARK (diferencia {[int(a - b) for a, b in zip(pos, d['play_raw'])]}). No muevo nada.")
        originales = {(i, a): bus.registro(i, a, n) for i in IDS for a, n, _ in R.REGISTROS}
        assert None not in originales.values()
        for i, p in zip(IDS, R.P_GAN):
            bus.escribir(i, 55, 1, 1)
            for a, n, val in R.REGISTROS:
                bus.escribir(i, a, n, p if a == 21 else val)
        bus.objetivo(pos)
        for i in IDS:
            bus.escribir(i, 40, 1, 1)
        movido = True
        seguir(bus, rampa(pos, a_raw(ctrl.paso(0, a_rad(pos)))), reloj=reloj, dormir=dormir, max_atraso=150)
        vig, hist, temps = Vigilante(200), [], []
        lec, ganancia, anterior, caliente = bus.leer(), 1.0, 0, False
        t0 = reloj()
        for k in range(len(q)):
            while reloj() - t0 < k * K.DT:
                dormir(0.0005)
            nueva = bus.leer(); lec = nueva or lec
            qm = a_rad([l[0] for l in lec])
            s = int(seg[k])
            if s != anterior:
                ganancia, anterior = 1.0, s
            temps = (temps + [max(l[4] for l in lec)])[-100:]
            caliente = caliente or np.median(temps) > TOPE_TEMP
            if s and (s in apagados or caliente):
                ganancia = max(ganancia - 0.05, 0.0)
            u = ctrl.paso(k, qm) + ganancia * exc[k]
            raw = np.round(a_raw(u))
            bus.objetivo(raw)
            vig.revisar(nueva, raw)
            e = qm - ref["q"][k]
            log.append((reloj() - t0, k, raw, np.array(lec, float), s))
            hist = (hist + [e])[-60:]
            if len(hist) == 60:
                v = R.vaiven(np.array(hist))
                if s and s not in apagados and (v > TOPE_VIB or np.abs(e).max() > TOPE_LEJOS):
                    apagados[s] = f"sacudida {np.degrees(v):.1f} grados, desvio {np.degrees(np.abs(e).max()):.1f}"
                if not s and (v > TOPE_VIAJE or np.abs(e).max() > np.radians(12)):
                    estado = f"CORTADA en el viaje: vibracion {np.degrees(v):.2f}"
                    break
        if estado != "completa":                         # volver deshaciendo el mismo camino, despacio
            quieto = [l[0] for l in bus.leer()]; bus.objetivo(quieto); dormir(0.5)
            camino = q[:log[-1][1] + 1][::-1]
            i = np.arange(0, len(camino) - 0.5, 0.5)
            camino = np.array([a_raw(np.array([np.interp(x, np.arange(len(camino)), camino[:, j]) for j in range(5)])) for x in i])
            seguir(bus, rampa(quieto, camino[0], vel=120.0), reloj=reloj, dormir=dormir, max_atraso=150)
            seguir(bus, camino, reloj=reloj, dormir=dormir, max_atraso=200)
        seguir(bus, rampa([l[0] for l in bus.leer()], d["fin_raw"]), reloj=reloj, dormir=dormir, max_atraso=150)
        lec = bus.leer()
        en_park = bool(lec and max(abs(l[0] - r) for l, r in zip(lec, d["fin_raw"])) < 80)
        if en_park:
            for i in IDS:
                bus.escribir(i, 40, 1, 0)
        print("RESULTADO " + json.dumps(dict(estado=estado, en_park=en_park, apagados=apagados, caliente=bool(caliente),
                                             temp_C=float(np.median(temps)), segundos=len(log) / 100)), flush=True)
    except BaseException as ex:
        if movido:
            lec = bus.leer()
            if lec:
                bus.objetivo([l[0] for l in lec])
        print("!!! DETENIDO TODO:", repr(ex), "-> el brazo queda sostenido donde esta", flush=True)
        raise
    finally:
        for (i, a), val in originales.items():
            bus.escribir(i, a, dict((x, n) for x, n, _ in R.REGISTROS)[a], val)
        if log:
            np.savez_compressed(carpeta / "exc.npz", t=[l[0] for l in log], k=[l[1] for l in log], orden=[l[2] for l in log],
                                lectura=[l[3] for l in log], seg=[l[4] for l in log])
        bus.cerrar()


if __name__ == "__main__":
    main()
