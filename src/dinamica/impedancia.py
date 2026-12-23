#!/usr/bin/env python3
"""DEMO de control de impedancia (tema 3, Md = Mx): la punta se comporta como un resorte y cede si la empujas. SIN --go no abre el puerto.
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 /usr/bin/python3 src/dinamica/impedancia.py resorte|anisotropo [--s 60] [--go]

  tau = J^T [ Kx (x0 - x) - Bx x' ] + g(q) + compensacion parcial de friccion + postura blanda en la muneca
  u   = q_medida + a tau          (servo como fuente de torque: sin esto seguiria rigido)
Fuera de las diapositivas: la compensacion de friccion y los topes de seguridad."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
pass  # scservo_sdk / paquetes: se instalan con pip (ver requirements.txt)
import curso as K                                                          # noqa: E402
from control_run import a_rad, a_raw                                       # noqa: E402
from dinamica_run import IDS, P_GAN, REGISTROS, Vigilante, rampa, seguir   # noqa: E402

MODOS = {                       # rigidez de la punta en N/m: X (lado a lado), Y (adelante-atras), Z (altura)
    "resorte": np.array([120.0, 120.0, 160.0]),
    "anisotropo": np.array([40.0, 150.0, 600.0]),     # suave de lado, firme en altura
}
MASA_EQ, ZETA = 0.30, 0.9
F_MAX = 6.0                      # N
ROCE = 0.6                       # fraccion de la friccion identificada que se compensa
MAX_CORR = np.radians(4.0)       # |u - q|
MAX_LEJOS = 0.14                 # m de la punta respecto al reposo
MAX_VEL = 2.5                    # rad/s


class Impedancia:
    def __init__(self, kx, q0):
        self.R = K.Rigido()
        self.kx, self.q0 = kx, q0.copy()
        self.bx = 2 * ZETA * np.sqrt(kx * MASA_EQ)
        self.x0 = self.R.punta(q0, np.zeros(5))[0].copy()
        self.v, self.previo = np.zeros(5), q0.copy()

    def paso(self, qm):
        self.v = 0.7 * self.v + 0.3 * (qm - self.previo) / K.DT
        self.previo = qm
        x, xv, J, _ = self.R.punta(qm, self.v)
        F = np.clip(self.kx * (self.x0 - x) - self.bx * xv, -F_MAX, F_MAX)
        g = self.R.g(qm)
        roce = ROCE * (K.M0["F"] + K.M0["G"] * np.abs(g)) * np.tanh(self.v / 0.25)
        postura = np.array([0.4, 0.0, 0.0, 1.5, 1.5]) * (self.q0 - qm) - np.array([0.05, 0.05, 0.05, 0.05, 0.04]) * self.v
        tau = J.T @ F + g + K.M0["o"] + roce + postura
        return qm + np.clip(K.M0["a"] * tau, -MAX_CORR, MAX_CORR), x


def oscila(H):
    """Vaiven de verdad: parte rapida grande (ventana CENTRADA: un empujon parejo da cero) y que cambia de sentido varias veces."""
    rapida = H[15:45] - np.array([H[i - 15:i + 16].mean(0) for i in range(15, 45)])
    grande = np.sqrt((rapida ** 2).mean(0)) > np.radians(0.9)
    cambios = (np.diff(np.sign(rapida), axis=0) != 0).sum(0)
    return bool(np.any(grande & (cambios >= 2)))


def lazo(bus, ctrl, q0, segundos, reloj, dormir, aviso=print):
    vig, log, hist = Vigilante(200), [], []
    lec = bus.leer()
    t0 = reloj()
    for k in range(int(segundos / K.DT)):
        while reloj() - t0 < k * K.DT:
            dormir(0.0005)
        nueva = bus.leer()
        lec = nueva or lec
        qm = a_rad([l[0] for l in lec])
        u, x = ctrl.paso(qm)
        mezcla = min(1.0, k * K.DT / 2.0)                 # pasa de rigido a blando en 2 s, sin saltos
        u = (1 - mezcla) * q0 + mezcla * u
        raw = np.round(a_raw(u))
        bus.objetivo(raw)
        vig.revisar(nueva, raw)
        log.append((reloj() - t0, qm, x, ctrl.x0 - x))
        if np.linalg.norm(x - ctrl.x0) > MAX_LEJOS:
            return log, "la punta se alejo mas de 14 cm"
        if np.abs(ctrl.v).max() > MAX_VEL:
            return log, "movimiento demasiado rapido"
        hist.append(qm)
        if len(hist) > 60:
            hist.pop(0)
            if oscila(np.array(hist)):
                return log, "vibracion"
    return log, "tiempo cumplido"


def ejecutar(bus, modo, segundos, salida, reloj=time.perf_counter, dormir=time.sleep, inicio=None):
    originales = {(i, a): bus.registro(i, a, n) for i in IDS for a, n, _ in REGISTROS}
    assert None not in originales.values()
    movido = False
    try:
        for i, p in zip(IDS, P_GAN):
            bus.escribir(i, 55, 1, 1)
            for a, n, val in REGISTROS:
                bus.escribir(i, a, n, p if a == 21 else (600 if a == 48 else val))      # par limitado al 60 %
        pos = [l[0] for l in bus.leer()]
        bus.objetivo(pos)
        for i in IDS:
            bus.escribir(i, 40, 1, 1)
        movido = True
        if inicio is not None and max(abs(a - b) for a, b in zip(pos, inicio)) <= 350:
            seguir(bus, rampa(pos, inicio, vel=150.0), reloj=reloj, dormir=dormir, max_atraso=150)
            dormir(0.5)
            pos = inicio
        q0 = a_rad(pos)
        ctrl = Impedancia(MODOS[modo], q0)
        log, motivo = lazo(bus, ctrl, q0, segundos, reloj, dormir)
        quieto = [l[0] for l in bus.leer()]
        bus.objetivo(quieto)                               # vuelve a rigido donde este
        d = np.array([l[3] for l in log]) * 1000
        print(f"Fin: {motivo} a los {log[-1][0]:.0f} s | desplazamiento maximo X {np.abs(d[:, 0]).max():.0f}, Y {np.abs(d[:, 1]).max():.0f}, Z {np.abs(d[:, 2]).max():.0f} mm "
              f"| al final a {np.linalg.norm(d[-1]):.0f} mm del reposo")
        np.savez_compressed(salida / f"impedancia_{modo}_{time.strftime('%Y%m%d_%H%M%S')}.npz", t=[l[0] for l in log], q=[l[1] for l in log],
                            x=[l[2] for l in log], desvio=[l[3] for l in log], kx=MODOS[modo])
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
    ap.add_argument("modo", choices=list(MODOS))
    ap.add_argument("--s", type=float, default=60.0)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    if not a.go:
        print(f"COMPROBACION: modo {a.modo}, rigidez {MODOS[a.modo].tolist()} N/m, {a.s:.0f} s - anade --go")
        return
    from bus_rapido import Bus
    (AQUI / "datos").mkdir(exist_ok=True)
    bus = Bus()
    try:
        ejecutar(bus, a.modo, a.s, AQUI / "datos", inicio=[2058, 1876, 1979, 3082, 2061])
    finally:
        bus.cerrar()


if __name__ == "__main__":
    main()
