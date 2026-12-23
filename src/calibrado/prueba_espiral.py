#!/usr/bin/env python3
"""Recorre ref_espiral.npz (o ref_verifica.npz) y en cada casilla mide con la camara el error. SIN --go no abre el puerto.
  OMP_NUM_THREADS=1 /usr/bin/python3 prueba_espiral.py ref_espiral.npz [--go]     (tablero VACIO, brazo en PLAY)"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dinamica"))
import curso as K                        # noqa: E402
import curso_run as R                    # noqa: E402
import prueba_mirar as PM                # noqa: E402
import suave                             # noqa: E402
from control_run import a_raw            # noqa: E402


def preparar(archivo, carpeta, ojo, foto=PM.camara):
    d = np.load(AQUI / archivo)
    ref = K.preparar(d["q"]); ref["play_raw"] = d["play_raw"]
    eventos = {e["foto"]: e for e in json.loads(str(d["eventos"]))}
    R.P_GAN = [10, 32, 32, 32, 32]
    K.M0["a"] = K.M0["a"] * np.array([2.0, 1, 1, 1, 1])
    suave.instalar()
    fabrica = K.Control
    informe, turno = [], threading.Lock()

    def mirar(e, q_raw):
        fila = dict(e, q_raw=q_raw)
        try:
            ruta = carpeta / f"{e['casilla']}.jpg"
            ruta.write_bytes(foto("wrist"))
            with turno:
                ojo.stdin.write(json.dumps(dict(foto=str(ruta), q_raw=q_raw)) + "\n"); ojo.stdin.flush()
                fila["medida"] = json.loads(ojo.stdout.readline())
        except Exception as ex:
            fila["medida"] = dict(error_mm=None, n=0, fallo=repr(ex))
        informe.append(fila)
        (carpeta / "informe.json").write_text(json.dumps(informe))
        if len(informe) % 8 == 0 or len(informe) == len(eventos):
            print(f"   {len(informe)}/{len(eventos)} casillas | medidas {sum(1 for f in informe if f['medida'].get('error_mm'))}", flush=True)

    class ConFoto:
        def __init__(self, *args):
            self.ctrl = fabrica(*args)

        def paso(self, k, qm):
            if k in eventos:
                threading.Thread(target=mirar, args=(eventos[k], [float(v) for v in a_raw(qm)]), daemon=True).start()
            return self.ctrl.paso(k, qm)

    K.Control = ConFoto
    return ref, eventos, informe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    gan = {**json.loads((R.AQUI / "curso_final.json").read_text())["ganancias"], "fino|hibrido": {}}
    if not a.go:
        d = np.load(AQUI / a.ref)
        print(f"COMPROBACION: {len(d['q']) / 100 / 60:.1f} min, {len(json.loads(str(d['eventos'])))} casillas - anade --go")
        return
    carpeta = AQUI / f"{Path(a.ref).stem[4:]}_{time.strftime('%Y%m%d_%H%M%S')}"
    carpeta.mkdir()
    ojo = PM.arrancar_ojo()
    PM.camara("wrist")
    ref, eventos, informe = preparar(a.ref, carpeta, ojo)
    from bus_rapido import Bus
    bus = Bus()
    try:
        R.ejecutar(bus, ref, ["fino"], gan, 0, carpeta, niveles=(1.0,))
        time.sleep(1.0)
    finally:
        bus.cerrar()
        ojo.stdin.close()
        print("Carpeta:", carpeta)


if __name__ == "__main__":
    main()
