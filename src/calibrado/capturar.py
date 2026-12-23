#!/usr/bin/env python3
"""Recorre las posturas de plan_calib.json y guarda foto de muneca + encoders en cada una. SIN --go no abre el puerto.
  python -I src/calibrado/capturar.py [--go]        (requiere el servidor de camaras)
Ante fallo o Ctrl+C: objetivo = posicion actual (sin soltar torque) y restaura registros."""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dinamica"))
from dinamica_run import IDS, P_GAN, REGISTROS, rampa, seguir      # noqa: E402

URL = "http://127.0.0.1:8766/wrist_raw.jpg"


def foto():
    return urllib.request.urlopen(URL, timeout=5).read()


def ejecutar(bus, plan, carpeta, reloj=time.perf_counter, dormir=time.sleep, camara=foto):
    pos = [l[0] for l in bus.leer()]
    if max(abs(a - b) for a, b in zip(pos, plan["play"])) > 100:
        raise SystemExit(f"El brazo no esta en PLAY (diferencia {[int(a - b) for a, b in zip(pos, plan['play'])]}). No muevo nada.")
    originales = {(i, a): bus.registro(i, a, n) for i in IDS for a, n, _ in REGISTROS}
    assert None not in originales.values()
    movido, filas = False, []
    ir = lambda desde, hasta: seguir(bus, rampa(desde, hasta, vel=300.0), reloj=reloj, dormir=dormir, max_atraso=150)
    try:
        for i, p in zip(IDS, P_GAN):
            bus.escribir(i, 55, 1, 1)
            for a, n, val in REGISTROS:
                bus.escribir(i, a, n, p if a == 21 else (600 if a == 48 else val))
        pos = [l[0] for l in bus.leer()]
        bus.objetivo(pos)
        for i in IDS:
            bus.escribir(i, 40, 1, 1)
        movido = True
        orden = pos
        for k, p in enumerate(plan["posturas"]):
            ir(orden, p["aprox"])
            ir(p["aprox"], p["raw"])
            orden = p["raw"]
            dormir(1.2)
            camara()
            dormir(0.25)
            antes = np.array([[l[0] for l in bus.leer()] for _ in range(10)])
            jpg = camara()
            despues = np.array([[l[0] for l in bus.leer()] for _ in range(10)])
            lect = bus.leer()
            q = np.median(np.vstack([antes, despues]), axis=0)
            (carpeta / f"pose_{k:02d}.jpg").write_bytes(jpg)
            filas.append(dict(k=k, orden=p["raw"], q_raw=q.tolist(), movio=float(np.abs(np.median(despues, 0) - np.median(antes, 0)).max()),
                              temp=[l[4] for l in lect], marcas_previstas=p["marcas"]))
            (carpeta / "capturas.json").write_text(json.dumps(filas, indent=1))
            if k % 10 == 9 or k == len(plan["posturas"]) - 1:
                print(f"  {k + 1}/{len(plan['posturas'])} posturas | temp max {max(l[4] for l in lect)} C", flush=True)
            if max(l[4] for l in lect) > 52:
                print("Temperatura sobre 52 C: termino aqui.")
                break
        ir(orden, plan["play"])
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
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--plan", default="plan_calib.json")
    ap.add_argument("--nombre", default="sesion", help="prefijo de la carpeta de fotos")
    a = ap.parse_args()
    plan = json.loads((AQUI / a.plan).read_text())
    if not a.go:
        print(f"COMPROBACION: {len(plan['posturas'])} posturas | camara {'responde' if len(foto()) > 10000 else 'NO responde'} - anade --go")
        return
    from bus_rapido import Bus
    carpeta = AQUI / f"{a.nombre}_{time.strftime('%Y%m%d_%H%M%S')}"
    carpeta.mkdir()
    bus = Bus()
    try:
        ejecutar(bus, plan, carpeta)
    finally:
        bus.cerrar()
        print("Sesion:", carpeta)


if __name__ == "__main__":
    main()
