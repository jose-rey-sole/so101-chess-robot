#!/usr/bin/env python3
"""Ejecuta un movimiento planificado por plan_mover.py: Slotine (lambda mitad) + correccion en reposo + mirar antes de
bajar (camara, o mapa si no puede medir) + pinza. Brazo en PLAY y pinza ya abierta. Codigos: 0 bien, 3 no agarro, 1 detenido.
  OMP_NUM_THREADS=1 /usr/bin/python3 mover_run.py plan.npz"""
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dinamica"))
sys.path.insert(0, str(AQUI))
import curso as K                        # noqa: E402
import curso_run as R                    # noqa: E402
import prueba_mirar as PM                # noqa: E402
import suave                             # noqa: E402
from control_run import a_raw            # noqa: E402
from mapa_uso import error_mapa          # noqa: E402

PINZA, PAR_CIERRE, PAR_ABRIR = 6, 60, 250
LENTO = os.environ.get("SO101_LENTO") == "1"
RAMPA_CORR = 90 if LENTO else 70                      # muestras para entrar y salir de la correccion de la camara
AJUSTE = Path(__file__).resolve().parent / "ajuste_mapa.json"


def desfase_mapa(medida=None, xy=None):
    """Cuanto se corrio el mapa de errores (camara - mapa), aprendido de las miradas con 4 cruces o mas. El mapa se
    midio una vez; si el tablero o la base se mueven, esto lo sigue (8-dic: iba 3 mm corrido)."""
    off = np.array(json.loads(AJUSTE.read_text())["desfase_mm"]) if AJUSTE.exists() else np.zeros(3)
    if medida and medida.get("error_mm") and medida.get("n", 0) >= 4 and not medida.get("fallo"):
        off = np.clip(0.7 * off + 0.3 * (np.array(medida["error_mm"]) - error_mapa(*xy)), -5.0, 5.0)
        AJUSTE.write_text(json.dumps(dict(desfase_mm=[round(float(v), 2) for v in off])))
    return off
TOPE_MM, TOPE_Z_MM = 6.0, 3.0


def correccion(m, e, R_tab):
    """-> (cambio de juntas, mm aplicados). Camara si midio; si no, mapa. Fuera del tablero no se corrige."""
    if e["descarte"]:
        return np.zeros(5), np.zeros(3), "descarte"
    medido = bool(m and m.get("error_mm"))
    mapa = error_mapa(*e["xy"]) + desfase_mapa(m, e["xy"])
    # con pocos cruces (tablero lleno) el promedio camara+mapa falla menos que cualquiera de los dos (p95 1,4 mm vs 2,9 y 3,6)
    pocos = medido and m.get("n", 0) < 10
    d = -(0.5 * (np.array(m["error_mm"]) + mapa) if pocos else np.array(m["error_mm"]) if medido else mapa)
    fuente = "camara+mapa" if pocos else "camara" if medido else "mapa"
    # Tablero imantado: la pieza esta en el centro, asi que si la red la ve corrida, el corrido es el brazo. Con cruces medidos
    # no hace falta; con el mapa (~1 mm) la red (~1,2 mm) solo entra cuando ve algo claramente mal: red de seguridad.
    if not medido and e["peon"] and m and m.get("peon_mm") and m["solape"] > 0.6 and 2.5 < np.hypot(*m["peon_mm"]) < 8.0:
        d[:2] += m["peon_mm"]; fuente += "+red"
    d[2] = np.clip(d[2], -TOPE_Z_MM, TOPE_Z_MM)
    d *= min(1.0, TOPE_MM / max(np.linalg.norm(d), 1e-9))
    return np.array(e["jinv"]) @ (R_tab @ d), d, fuente


def preparar(plan, carpeta, ojo, bus_ref, foto=PM.camara):
    d = np.load(plan)
    ref = K.preparar(d["q"]); ref["play_raw"] = d["play_raw"]
    ref["fin_raw"] = d["fin_raw"]; ref["sin_regreso"] = True
    if "lim_vib" in d.files:
        ref["lim_vib"] = d["lim_vib"]
    eventos = json.loads(str(d["eventos"])); R_tab = d["R_tablero"]
    if "corr" in d.files and np.any(d["corr"]):               # viajes sin pieza: Slotine-Li sigue la referencia corregida
        nueva = K.preparar(d["q"] + d["corr"])
        for k_ in ("q", "v", "a"):
            ref[k_] = nueva[k_]                               # el sentido de la friccion (s) se queda el del plan
    R.P_GAN = [10, 32, 32, 32, 32]
    K.M0["a"] = K.M0["a"] * np.array([2.0, 1, 1, 1, 1])
    suave.instalar()
    if not LENTO:                                   # correccion en reposo antes: el brazo llega ya asentado
        suave.ESPERA, suave.RAMPA = 30, 25
    fabrica = K.Control
    medidas, estado = {}, dict(agarro=None, hechos=[])

    def mirar(i, e, qm):
        try:
            ruta = carpeta / f"{i}_mirar.jpg"
            ruta.write_bytes(foto("wrist"))
            pedido = dict(foto=str(ruta), q_raw=[float(v) for v in a_raw(qm)])
            if e["peon"]:
                pedido["peon"] = e["xy"]
            ojo.stdin.write(json.dumps(pedido) + "\n"); ojo.stdin.flush()
            medidas[i] = json.loads(ojo.stdout.readline())
        except Exception as ex:
            medidas[i] = dict(error_mm=None, n=0, fallo=repr(ex))

    def pinza(e):
        bus = bus_ref[0]
        if e["tipo"] in ("preparar_pinza", "cerrar", "apretar"):
            vel, par = dict(preparar_pinza=(600, PAR_ABRIR), cerrar=(600, 150), apretar=(270 if LENTO else 450, PAR_CIERRE))[e["tipo"]]
            for addr, n, v in ((41, 1, 12), (46, 2, vel), (48, 2, par), (42, 2, e["raw"])):
                bus.escribir(PINZA, addr, n, v)
            if e["tipo"] == "apretar":
                estado["limite"] = e["raw"]
        else:
            pos = bus.registro(PINZA, 56, 2)
            # si llego al limite de cierre no habia nada entre las yemas
            estado["agarro"] = pos is not None and pos < estado["limite"] - 15
            print(f"FASE soltar en {e['casilla']}: la pinza iba en {0.8 + 14.4 * (3917.8 - pos) * 2 * np.pi / 4096:.1f} mm -> {'con pieza' if estado['agarro'] else 'VACIA'}", flush=True)
            for addr, n, v in ((41, 1, 12), (46, 2, 600), (48, 2, PAR_ABRIR), (42, 2, e["raw"])):
                bus.escribir(PINZA, addr, n, v)

    class ConTodo:
        def __init__(self, *args):
            self.ctrl = fabrica(*args)

        def paso(self, k, qm):
            for i, e in enumerate(eventos):
                if e["tipo"] == "mirar":
                    if k == e["foto"] and not e["descarte"]:
                        threading.Thread(target=mirar, args=(i, e, qm.copy()), daemon=True).start()
                    elif k == e["aplicar"]:
                        dq, puesto, fuente = correccion(medidas.get(i), e, R_tab)
                        n = e["fin"] - e["aplicar"]
                        peso = np.minimum(1.0, np.minimum(np.arange(n) / RAMPA_CORR, (n - np.arange(n)) / RAMPA_CORR))
                        ref["q"][e["aplicar"]:e["fin"]] += (peso * peso * (3 - 2 * peso))[:, None] * dq
                        estado["hechos"].append(dict(casilla=e["casilla"], medida=medidas.get(i), puesto_mm=[float(v) for v in puesto], fuente=fuente))
                        print(f"FASE {e['casilla']}: corrijo ({puesto[0]:+.1f}, {puesto[1]:+.1f}, {puesto[2]:+.1f}) mm [{fuente}]", flush=True)
                elif k == e["k"]:
                    pinza(e)
            return self.ctrl.paso(k, qm)

    K.Control = ConTodo
    return ref, eventos, estado


def ejecutar(plan, carpeta, bus, ojo, foto=PM.camara, **reloj):
    bus_ref = [bus]
    ref, _, estado = preparar(plan, carpeta, ojo, bus_ref, foto)
    if os.environ.get("SO101_CON_CORTE") != "1":          # 8-dic, pedido: el juego no corta por vibracion (se graba igual)
        ref["lim_vib"] = np.full(len(ref["q"]), np.inf)
    if not LENTO:
        ref["max_atraso"] = 280                       # a 120 deg/s el atraso normal ronda 200 cuentas (153 a 92 deg/s)
    shutil.copy(plan, carpeta / "plan.npz")               # lo que se queria hacer, junto a lo que se hizo
    gan = {**json.loads((R.AQUI / "curso_final.json").read_text())["ganancias"], "fino|hibrido": {}}
    pos = bus.registro(PINZA, 56, 2)
    bus.escribir(PINZA, 42, 2, pos); bus.escribir(PINZA, 40, 1, 1)
    R.ejecutar(bus, ref, ["fino"], gan, 0, carpeta, niveles=(1.0,), **reloj)
    (carpeta / "informe.json").write_text(json.dumps(estado["hechos"], indent=1))
    resumen = json.loads(sorted(carpeta.glob("curso_resumen_*.json"))[-1].read_text())
    if any(v != "completa" for v in resumen.values()):
        return 1
    d = np.load(plan)
    if bool(d["suelta"]):                                       # en PARK el brazo descansa: se suelta como siempre
        lec = bus.leer()
        if lec and max(abs(l[0] - r) for l, r in zip(lec, d["fin_raw"])) < 80:
            for i in R.IDS:
                bus.escribir(i, 40, 1, 0)
            print("FASE en PARK, par apagado", flush=True)
    return 0 if estado["agarro"] else 3


class OjoEnSegundoPlano:
    """El proceso de vision arranca en un hilo; el primer uso espera a que este listo."""

    def __init__(self):
        self.proc = None
        self.hilo = threading.Thread(target=self._arrancar, daemon=True)
        self.hilo.start()

    def _arrancar(self):
        self.proc = PM.arrancar_ojo()

    @property
    def stdin(self):
        self.hilo.join(timeout=15)
        return self.proc.stdin

    @property
    def stdout(self):
        self.hilo.join(timeout=15)
        return self.proc.stdout

    def cerrar(self):
        self.hilo.join(timeout=15)
        if self.proc is not None:
            self.proc.stdin.close()


def main():
    plan = Path(sys.argv[1])
    carpeta = AQUI / "partidas" / time.strftime("%Y%m%d_%H%M%S")
    carpeta.mkdir(parents=True)
    ojo = OjoEnSegundoPlano()                                   # arranca mientras el brazo ya esta viajando
    from bus_rapido import Bus
    bus = Bus()
    try:
        return ejecutar(plan, carpeta, bus, ojo)
    finally:
        bus.cerrar()
        ojo.cerrar()


if __name__ == "__main__":
    sys.exit(main())
