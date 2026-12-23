#!/usr/bin/env python3
"""Reidentifica el modelo dinamico con los ajustes ACTUALES de los servos (pan P10, D48), con las mismas trayectorias.
  /usr/bin/python3 reidentificar.py --go     mueve el robot (tablero VACIO, brazo en PLAY) -> datos_p10d48/
  /usr/bin/python3 reidentificar.py ajustar  ajusta y compara con el modelo anterior en la trayectoria no usada (no mueve)"""
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
pass  # scservo_sdk / paquetes: se instalan con pip (ver requirements.txt)
DATOS = AQUI / "datos_p10d48"
NIVELES = ["lento", "medio", "rapido", "validacion"]
P_AHORA, D_AHORA = [10, 32, 32, 32, 32], 48


def mover(bus=None, salida=None, **reloj):
    import dinamica_run as D
    D.P_GAN = P_AHORA
    D.REGISTROS = [(a, n, D_AHORA if a == 22 else v) for a, n, v in D.REGISTROS]
    planes = [(n, dict(np.load(AQUI / f"exc_{n}.npz"))) for n in NIVELES]
    salida = salida or DATOS
    salida.mkdir(exist_ok=True)
    propio = bus is None
    if propio:
        from bus_rapido import Bus
        bus = Bus()
    try:
        D.ejecutar(bus, planes, salida, **reloj)
    finally:
        if propio:
            bus.cerrar()


def ajustar():
    import mejorar as M
    cargar = lambda n: M.cargar(str(sorted(DATOS.glob(f"dyn_{n}_*.npz"))[-1]))
    aj, val = [cargar(n) for n in NIVELES[:3]], cargar("validacion")
    nombre = "Stribeck (ronda 1)"
    nom = M.ESTRUCTURAS[nombre]
    p = M.ajustar(nom, aj, iters=30)
    viejo = json.loads((AQUI / "modelo_mejorado.json").read_text())["parametros"]
    pv = np.array([[viejo[a][k] for k in nom] for a in M.ARM])
    pv[0, nom.index("a")] *= 2.0                          # como se usa hoy: base mas blanda compensada duplicando
    res = {}
    for etiqueta, par in (("modelo anterior (como se usa hoy)", pv), ("modelo reidentificado", p)):
        sim = M.simular(par[None], nom, [val])[0][0]
        e = M.error_punta(val, sim)
        rms = np.degrees(np.sqrt(np.mean((sim - val["q"])[M.REC] ** 2, 0)))
        res[etiqueta] = dict(media=float(e.mean()), p95=float(np.percentile(e, 95)), max=float(e.max()))
        print(f"{etiqueta:36s} punta: media {e.mean():.2f} mm | p95 {np.percentile(e, 95):.2f} | max {e.max():.2f} | por junta (deg) " + " ".join(f"{a} {b:.2f}" for a, b in zip(M.NOMBRE, rms)))
    print("blandura del servo 'a' (deg/Nm) anterior -> nueva: " + " ".join(f"{n} {np.degrees(pv[j, 0]):.2f}->{np.degrees(p[j, 0]):.2f}" for j, n in enumerate(M.NOMBRE)))
    (AQUI / "modelo_p10d48.json").write_text(json.dumps(dict(estructura=nombre, ajustes=dict(P=P_AHORA, D=D_AHORA), parametros={a: dict(zip(nom, map(float, p[j]))) for j, a in enumerate(M.ARM)},
                                                            validacion=res, adoptado=False, fecha=time.strftime("%Y-%m-%d %H:%M")), indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["--go"]:
        mover()
    elif sys.argv[1:] == ["ajustar"]:
        ajustar()
    else:
        print(__doc__)
