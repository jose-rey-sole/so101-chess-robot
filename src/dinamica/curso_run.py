#!/usr/bin/env python3
"""Ejecuta en el robot las leyes completas del curso (curso.py), cada una al 50 % de ganancias y, si va bien, al 100 %. SIN --go no abre el puerto.
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 /usr/bin/python3 src/dinamica/curso_run.py [--solo tc slotine] [--peso_g 0] [--go]

Vibracion o desvio -> se corta ESA pasada, el brazo se detiene, vuelve despacio a PLAY y sigue con la siguiente.
Corriente, temperatura, motor saturado, atraso grande o bus mudo -> se detiene TODO (el brazo queda sostenido)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
pass  # scservo_sdk / paquetes: se instalan con pip (ver requirements.txt)
import curso as K                                                          # noqa: E402
import ley                                                                 # noqa: E402
from control_run import a_rad, a_raw                                       # noqa: E402
from dinamica_run import IDS, P_GAN, REGISTROS, Vigilante, rampa, seguir   # noqa: E402

ORDEN = ["pdg", "tc", "rid", "slotine", "smc_sat", "smc_sgn", "imp"]       # de mas tranquilo a mas arriesgado
MAX_SEGUIMIENTO = np.radians(10.0)
MAX_VIBRACION = np.radians(0.5)          # RMS de la parte rapida del error durante 0,3 s (lo normal es 0,1 a 0,2 grados)


class Vibra(RuntimeError):
    pass


def temperatura(bus):
    """El bus a veces devuelve temperaturas corruptas (150 C): mediana de 7 lecturas por servo."""
    v = [l for l in (bus.leer() for _ in range(7)) if l]
    return float(np.median([[s[4] for s in l] for l in v], axis=0).max())


def escalar(tipo, g, f):
    """f = intensidad de la realimentacion."""
    out = dict(g)
    for k in out:
        if k in ("kp", "kd", "ki", "kx", "kn", "rho", "gamma"):
            out[k] *= f
        elif k == "lam":
            out[k] *= np.sqrt(f)
    return out


def vaiven(H):
    """Amplitud de la parte rapida (ventana CENTRADA: un retraso que crece parejo da cero) solo si cambia de sentido; si no, 0."""
    rapida = H[15:45] - np.array([H[i - 15:i + 16].mean(0) for i in range(15, 45)])
    cambios = (np.diff(np.sign(rapida), axis=0) != 0).sum(0)
    return float(np.where(cambios >= 2, np.sqrt((rapida ** 2).mean(0)), 0.0).max())


def correr(bus, ref, ctrl, reloj, dormir):
    n = len(ref["q"])
    vig, log, hist = Vigilante(ref.get("max_atraso", 200)), [], []
    lim = ref.get("lim_vib")                 # limite por muestra (rad): mas holgado cuando se va por encima de las piezas
    lec, mal = bus.leer(), 0
    t0 = reloj()
    for k in range(n):
        while reloj() - t0 < k * K.DT:
            dormir(0.0005)
        nueva = bus.leer()
        lec = nueva or lec
        qm = a_rad([l[0] for l in lec])
        c0 = time.perf_counter()
        u = np.clip(ctrl.paso(k, qm), ref["q"][k] - np.radians(10), ref["q"][k] + np.radians(10))
        calculo = time.perf_counter() - c0
        raw = np.round(a_raw(u))
        bus.objetivo(raw)
        try:
            vig.revisar(nueva, raw)
        except RuntimeError as ex:                       # guarda de choque / corriente / temperatura: que quede grabado
            raise Vibra(str(ex), log) from ex
        e = qm - ref["q"][k]
        log.append((reloj() - t0, k, raw, np.array(lec, float), calculo))
        mal = mal + 1 if np.abs(e).max() > MAX_SEGUIMIENTO else 0
        if mal >= 10:
            raise Vibra("se aleja de la referencia", log)
        hist.append(e)
        if len(hist) > 60:
            hist.pop(0)
            v = vaiven(np.array(hist))
            if v > (MAX_VIBRACION if lim is None else lim[max(k - 60, 0):k + 1].min()):
                raise Vibra(f"vibracion {np.degrees(v):.2f} grados", log)
    return log


class DelJuego:
    """El controlador con el que se juega (control/controller.py: ClosedLoopController), al ritmo del juego:
    calcula cada 3 ciclos (~33 Hz) e interpola las ordenes entremedio. Los limites de envio son los de pick_place_real.py."""

    def __init__(self, q_ref):
        P = Path(__file__).resolve().parents[1] / "control"
        sys.path.insert(0, str(P))
        from controller import ClosedLoopController
        from so101_kin import SO101Kin, load_config
        cfg = load_config()
        self.kin = SO101Kin(cfg=cfg)
        self.ctrl = ClosedLoopController(self.kin, cfg)
        fk = [self.kin.fk(q) for q in q_ref]
        self.p = np.array([x[0] for x in fk]); self.R = [x[1] for x in fk]
        self.v = np.gradient(self.p, K.DT, axis=0)
        self.q_prev = self.q_old = self.qc = None

    def paso(self, k, qm):
        if self.qc is None:
            self.ctrl.reset(qm); self.q_prev = self.q_old = self.qc = qm.copy()
        fase = k % 3
        if fase == 0:
            R = self.R[k]
            qc, _ = self.ctrl.step(qm, self.p[k], self.v[k], R[:, 2], R[:, 0], 3 * K.DT)
            lim = min(2.6 * 3 * K.DT, 0.10)
            qc = np.clip(self.q_prev + np.clip(qc - self.q_prev, -lim, lim), self.kin.lo + 0.03, self.kin.hi - 0.03)
            self.q_old, self.qc, self.q_prev = self.q_prev, qc, qc
            self.ctrl.accept_sent(qc)
        return self.q_old + (self.qc - self.q_old) * (fase + 1) / 3


def guardar(log, arch):
    np.savez_compressed(arch, t=[l[0] for l in log], k=[l[1] for l in log], orden=[l[2] for l in log], lectura=[l[3] for l in log], calculo=[l[4] for l in log])


def ejecutar(bus, ref, tipos, gan, peso_g, salida, reloj=time.perf_counter, dormir=time.sleep, niveles=(0.5, 1.0), reps=1):
    pos = [l[0] for l in bus.leer()]
    play = ref["play_raw"]
    fin = ref.get("fin_raw", play)                       # donde debe quedar al terminar (por defecto, donde empezo)
    if max(abs(a - b) for a, b in zip(pos, play)) > 100:
        raise SystemExit(f"El brazo no esta en PLAY (diferencia {[int(a - b) for a, b in zip(pos, play)]}). No muevo nada.")
    originales = {(i, a): bus.registro(i, a, n) for i in IDS for a, n, _ in REGISTROS}
    assert None not in originales.values()
    movido, resumen = False, {}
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
        descartados = set()                                  # un controlador que vibro no se vuelve a intentar a ese nivel o mayor
        for rep, tipo in [(r, t) for r in range(reps) for t in tipos]:      # por rondas: reparte la deriva termica entre todos
            for f in niveles:
                if (tipo, f) in descartados:
                    break
                seguir(bus, rampa([l[0] for l in bus.leer()], a_raw(ref["q"][0])), reloj=reloj, dormir=dormir, max_atraso=150)
                dormir(0.7)
                if tipo == "juego":
                    ctrl = DelJuego(ref["q"])
                elif tipo == "suaveB":                                  # mi ley anterior (ley.py), mismo recorrido y mismas guardas
                    previo = json.loads((AQUI / "controladores_sim.json").read_text())["ganancias"]
                    ctrl = ley.Control(tipo, dict(np.load(AQUI / "ctrl_prueba.npz")), previo)
                else:
                    ctrl = K.Control(tipo, "hibrido", ref, escalar(tipo, gan[f"{tipo}|hibrido"], f))
                nombre = f"curso_{tipo}_{int(f * 100)}_{peso_g:.0f}g_{time.strftime('%Y%m%d_%H%M%S')}.npz"
                try:
                    log = correr(bus, ref, ctrl, reloj, dormir)
                    estado = "completa"
                except Vibra as e:
                    quieto = [l[0] for l in bus.leer()]
                    bus.objetivo(quieto)                              # detener ya
                    estado, log = "CORTADA: " + e.args[0], e.args[1]
                    dormir(0.5)
                    if ref.get("volver_por_camino"):             # deshacer lo recorrido, a media velocidad (ensayos sin pieza)
                        camino = ref["q"][log[-1][1]::-1]
                        i = np.arange(0, len(camino) - 0.5, 0.5)
                        camino = np.array([a_raw(np.array([np.interp(x, np.arange(len(camino)), camino[:, j]) for j in range(5)])) for x in i])
                        seguir(bus, rampa(quieto, camino[0], vel=120.0), reloj=reloj, dormir=dormir, max_atraso=150)
                        seguir(bus, camino, reloj=reloj, dormir=dormir, max_atraso=150)
                    elif not ref.get("sin_regreso"):              # entre piezas, volver en linea recta puede tumbarlas
                        seguir(bus, rampa(quieto, play, vel=180.0), reloj=reloj, dormir=dormir, max_atraso=150)
                guardar(log, salida / nombre)
                resumen[f"{tipo}|{int(f * 100)}|{rep + 1}"] = estado
                if estado != "completa":
                    descartados.update((tipo, x) for x in niveles if x >= f)
                temp = temperatura(bus)
                print(f"ronda {rep + 1}  {tipo:8s} {int(f * 100):3d} %: {estado} ({log[-1][0]:.0f} s) | temp max {temp:.0f} C", flush=True)
                if estado != "completa" or temp > 50:
                    break
            if temperatura(bus) > 50:
                print("Temperatura sobre 50 C: termino aqui para dejar enfriar.")
                break
        if ref.get("sin_regreso") and any(v != "completa" for v in resumen.values()):
            print("Cortada: el brazo queda sostenido donde esta.")
        else:
            seguir(bus, rampa([l[0] for l in bus.leer()], fin), reloj=reloj, dormir=dormir, max_atraso=150)
            print("Terminado en PLAY, sosteniendo.")
    except BaseException as e:
        if movido:
            lec = bus.leer()
            if lec:
                bus.objetivo([l[0] for l in lec])
        print("!!! DETENIDO TODO:", repr(e), "-> el brazo queda sostenido donde esta")
        raise
    finally:
        for (i, a), val in originales.items():
            bus.escribir(i, a, dict((x, n) for x, n, _ in REGISTROS)[a], val)
        print("Registros originales restaurados.")
        (salida / f"curso_resumen_{peso_g:.0f}g_{time.strftime('%H%M%S')}.json").write_text(json.dumps(resumen, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", nargs="+", choices=ORDEN + ["suaveB", "juego"], default=ORDEN)
    ap.add_argument("--peso_g", type=float, default=0.0)
    ap.add_argument("--niveles", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    d = np.load(AQUI / "ref_prueba.npz")
    ref = K.preparar(d["q"]); ref["play_raw"] = d["play_raw"]
    gan = json.loads((AQUI / "curso_final.json").read_text())["ganancias"]
    gan.setdefault("pdg|hibrido", json.loads((AQUI / "curso_sim.json").read_text())["ganancias"]["pdg|hibrido"])
    if not all(0.2 <= x <= 1.6 for x in a.niveles):
        ap.error("niveles entre 0.2 y 1.6")
    if not a.go:
        print(f"COMPROBACION: {len(a.solo)} controladores x {len(a.niveles)} niveles x {a.reps} rondas, hasta {len(a.solo) * len(a.niveles) * a.reps * (len(ref['q']) * K.DT + 5) / 60:.0f} min - anade --go")
        return
    from bus_rapido import Bus
    (AQUI / "datos").mkdir(exist_ok=True)
    bus = Bus()
    try:
        ejecutar(bus, ref, a.solo, gan, a.peso_g, AQUI / "datos", niveles=tuple(a.niveles), reps=a.reps)
    finally:
        bus.cerrar()


if __name__ == "__main__":
    main()
