#!/usr/bin/env python3
"""UN ensayo sin pieza: ejecuta un plan (PARK -> sobre la casilla -> PARK) con Slotine-Li y mide cuanto vibro.
  OMP_NUM_THREADS=1 /usr/bin/python3 ensayo.py plan.npz carpeta [--falso | --falso-vibra | --gemelo]
Ultima linea: RESULTADO {json}. Si el freno de vibracion corta, vuelve a PARK deshaciendo el mismo camino.
--falso usa un brazo de mentira (para probar el codigo), --gemelo el MuJoCo con la dinamica medida; sin esas opciones
MUEVE EL ROBOT."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "calibrado"), str(Path(__file__).resolve().parents[1] / "dinamica")]
import mover_run as MR          # noqa: E402
import curso as K               # noqa: E402
import curso_run as R           # noqa: E402
from control_run import a_rad   # noqa: E402


class BrazoFalso:
    """Sigue la orden con retraso. vibra=True anade un temblor de 2 grados al hombro hacia el segundo 3."""

    def __init__(self, raw0, vibra):
        self.pos = np.array(raw0, float); self.meta = self.pos.copy(); self.reg = {}; self.n = 0; self.vibra = vibra

    def leer(self):
        self.pos += 0.6 * (self.meta - self.pos)
        self.n += 1
        p = self.pos.copy()
        if self.vibra and 300 < self.n < 500:
            p[1] += 23 * np.sin(2 * np.pi * 6 * self.n / 100)
        return [(float(v), 0, 0, 123, 35, 100.0) for v in p]

    def objetivo(self, raw):
        self.meta = np.array(raw, float)

    def registro(self, i, addr, n=1):
        return self.reg.get((i, addr), 2958 if addr == 56 else 0)

    def escribir(self, i, addr, n, v):
        self.reg[(i, addr)] = int(v)

    def cerrar(self):
        pass


def medir(log, q_ref, lim):
    """Temblor de la punta en mm (parte rapida del error, la que cambia en menos de 0,3 s)."""
    k = log["k"]
    e = np.array([a_rad(a) for a in log["lectura"][:, :, 0]]) - q_ref[k]
    rapida = e - np.array([e[max(i - 15, 0):i + 16].mean(0) for i in range(len(e))])
    Rg = K.Rigido()
    J = [Rg.punta(q_ref[i], np.zeros(5))[2] for i in k[::10]]
    mm = np.array([np.linalg.norm(J[i // 10] @ rapida[i]) for i in range(len(e))]) * 1000
    ventana = np.sqrt(np.convolve(mm ** 2, np.ones(50) / 50, "valid"))
    desvio = np.array([np.linalg.norm(J[i // 10] @ e[i]) for i in range(len(e))]) * 1000      # cuanto se aparta del plan
    cerca = lim[k] < np.radians(0.75)
    freno = max(R.vaiven(e[i - 60:i]) for i in range(60, len(e) + 1))
    return dict(desvio_mm=float(desvio.max()), desvio_cerca_mm=float(desvio[cerca].max()) if cerca.any() else 0.0,
                freno_grados=float(np.degrees(freno)), rms_mm=float(np.sqrt((mm ** 2).mean())), pico_mm=float(ventana.max()),
                hombro_grados=float(np.degrees(np.sqrt((rapida[:, 1] ** 2).mean()))))


def main():
    plan, carpeta = Path(sys.argv[1]), Path(sys.argv[2])
    falso = next((a for a in sys.argv[3:] if a.startswith(("--falso", "--gemelo"))), None)
    carpeta.mkdir(parents=True, exist_ok=True)
    d = np.load(plan)
    reloj = {}
    if falso == "--gemelo":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "gemelo"))
        from brazo_gemelo import BrazoGemelo
        bus = BrazoGemelo(d["play_raw"])
        reloj = dict(reloj=bus.reloj, dormir=bus.dormir)
    elif falso:
        bus = BrazoFalso(d["play_raw"], falso == "--falso-vibra")
        t = [0.0]
        reloj = dict(reloj=lambda: t[0], dormir=lambda s: t.__setitem__(0, t[0] + s))
    else:
        from bus_rapido import Bus
        bus = Bus()
    try:
        sin_camara = dict(foto=lambda *_: b"") if falso else {}            # en simulacion no se toca la camara real
        ref, _, _ = MR.preparar(plan, carpeta, None, [bus], **sin_camara)
        ref["sin_regreso"], ref["volver_por_camino"] = False, True
        if "--correccion" in sys.argv:             # aprendizaje iterativo: Slotine-Li sigue la referencia corregida
            nueva = K.preparar(d["q"] + np.load(sys.argv[sys.argv.index("--correccion") + 1])["c"])
            for k_ in ("q", "v", "a"):
                ref[k_] = nueva[k_]                # el sentido de la friccion (s) se queda el del plan original
        gan = {**json.loads((R.AQUI / "curso_final.json").read_text())["ganancias"], "fino|hibrido": {}}
        bus.escribir(MR.PINZA, 42, 2, bus.registro(MR.PINZA, 56, 2)); bus.escribir(MR.PINZA, 40, 1, 1)
        R.ejecutar(bus, ref, ["fino"], gan, 0, carpeta, niveles=(1.0,), **reloj)
        estado = list(json.loads(sorted(carpeta.glob("curso_resumen_*.json"))[-1].read_text()).values())[0]
        log = np.load(sorted(carpeta.glob("curso_fino_*.npz"))[-1])
        res = dict(estado=estado, recorrido=float(log["k"][-1] + 1) / len(d["q"]), segundos=len(d["q"]) / 100,
                   temp_C=R.temperatura(bus), **medir(log, d["q"], d["lim_vib"]))     # siempre contra el plan original
        lec = bus.leer()
        res["en_park"] = bool(lec and max(abs(l[0] - r) for l, r in zip(lec, d["fin_raw"])) < 80)
        if res["en_park"]:                                   # en PARK el brazo descansa: se suelta
            for i in R.IDS:
                bus.escribir(i, 40, 1, 0)
        print("RESULTADO " + json.dumps(res), flush=True)
    finally:
        bus.cerrar()


if __name__ == "__main__":
    main()
