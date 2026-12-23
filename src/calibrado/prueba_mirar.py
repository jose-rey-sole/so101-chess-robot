#!/usr/bin/env python3
"""Ejecuta ref_mirar.npz con Slotine (lambda mitad) + correccion en reposo. En la 2a vuelta, antes de bajar, mide con la camara
cuanto se equivoca la calibracion y desplaza el resto de la bajada (maximo 6 mm; si no puede medir, no corrige). SIN --go no abre el puerto.
  OMP_NUM_THREADS=1 /usr/bin/python3 prueba_mirar.py [--go]       (brazo en PLAY, servidor de camaras)"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dinamica"))
import curso as K                        # noqa: E402
import curso_run as R                    # noqa: E402
import suave                             # noqa: E402
from control_run import a_raw            # noqa: E402

VENV = Path(sys.executable)
TOPE_MM, TOPE_Z_MM = 6.0, 3.0


def camara(cual):
    return urllib.request.urlopen(f"http://127.0.0.1:8766/{cual}_raw.jpg", timeout=5).read()


def arrancar_ojo():
    ojo = subprocess.Popen([str(VENV), str(AQUI / "mirar.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                           env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    while True:
        linea = ojo.stdout.readline()
        assert linea, "el proceso de vision no arranco"
        if linea.strip() == "listo":
            return ojo


def correccion(error_mm, R_tab, Ji):
    """Error medido (real - modelo, marco tablero) -> cuanto mover las juntas para anularlo."""
    d = -np.array(error_mm)
    d[2] = np.clip(d[2], -TOPE_Z_MM, TOPE_Z_MM)
    n = np.linalg.norm(d)
    d *= min(1.0, TOPE_MM / max(n, 1e-9))
    return np.array(Ji) @ (R_tab @ d), d


def preparar(carpeta, ojo, foto=camara):
    d = np.load(AQUI / "ref_mirar.npz")
    ref = K.preparar(d["q"]); ref["play_raw"] = d["play_raw"]
    eventos = json.loads(str(d["eventos"])); R_tab = d["R_tablero"]
    R.P_GAN = [10, 32, 32, 32, 32]
    K.M0["a"] = K.M0["a"] * np.array([2.0, 1, 1, 1, 1])
    suave.instalar()
    fabrica = K.Control
    medidas, informe = {}, []

    def mirar(i, qm):
        try:
            ruta = carpeta / f"{i}_mirar.jpg"
            ruta.write_bytes(foto("wrist"))
            ojo.stdin.write(json.dumps(dict(foto=str(ruta), q_raw=[float(v) for v in a_raw(qm)])) + "\n"); ojo.stdin.flush()
            medidas[i] = json.loads(ojo.stdout.readline())
        except Exception as e:
            medidas[i] = dict(error_mm=None, n=0, fallo=repr(e))

    def guardar(i):
        for cual in ("wrist", "fixed"):
            try:
                (carpeta / f"{i}_abajo_{cual}.jpg").write_bytes(foto(cual))
            except OSError as e:
                print("sin foto", cual, e)

    class ConVista:
        def __init__(self, *args):
            self.ctrl = fabrica(*args)

        def paso(self, k, qm):
            for i, e in enumerate(eventos):
                if k == e["foto"]:
                    threading.Thread(target=mirar, args=(i, qm.copy()), daemon=True).start()
                elif k == e["aplicar"]:
                    m = medidas.get(i)
                    vuelta = "CON correccion" if e["corregir"] else "sin corregir"
                    txt = "no pude medir" if not m or not m.get("error_mm") else f"error medido x {m['error_mm'][0]:+.1f} y {m['error_mm'][1]:+.1f} z {m['error_mm'][2]:+.1f} mm ({m['n']} cruces)"
                    puesta = [0.0, 0.0, 0.0]
                    if e["corregir"] and m and m.get("error_mm"):
                        dq, puesta = correccion(m["error_mm"], R_tab, e["jinv"])
                        n = e["fin"] - e["aplicar"]
                        peso = np.minimum(1.0, np.minimum(np.arange(n) / 90, (n - np.arange(n)) / 90))
                        peso = peso * peso * (3 - 2 * peso)
                        ref["q"][e["aplicar"]:e["fin"]] += peso[:, None] * dq
                    informe.append(dict(i=i, cruce=e["nombre"], corregir=e["corregir"], medida=m, puesta_mm=[float(v) for v in puesta]))
                    print(f"   {e['nombre']:10s} ({vuelta}): {txt}", flush=True)
                elif k == e["medir"]:
                    threading.Thread(target=guardar, args=(i,), daemon=True).start()
            return self.ctrl.paso(k, qm)

    K.Control = ConVista
    return ref, eventos, informe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    carpeta = AQUI / f"mirar_{time.strftime('%Y%m%d_%H%M%S')}"
    gan = {**json.loads((R.AQUI / "curso_final.json").read_text())["ganancias"], "fino|hibrido": {}}
    if not a.go:
        d = np.load(AQUI / "ref_mirar.npz")
        print(f"COMPROBACION: {len(d['q']) / 100:.0f} s, {len(json.loads(str(d['eventos'])))} visitas - anade --go")
        return
    carpeta.mkdir()
    ojo = arrancar_ojo()
    camara("wrist")
    ref, eventos, informe = preparar(carpeta, ojo)
    from bus_rapido import Bus
    bus = Bus()
    try:
        R.ejecutar(bus, ref, ["fino"], gan, 0, carpeta, niveles=(1.0,))
    finally:
        bus.cerrar()
        ojo.stdin.close()
        (carpeta / "informe.json").write_text(json.dumps(informe, indent=1))
        print("Carpeta:", carpeta)


if __name__ == "__main__":
    main()
