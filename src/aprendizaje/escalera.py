#!/usr/bin/env python3
"""Hasta donde se puede acelerar el viaje SIN pieza (PARK <-> sobre la casilla), medido en el robot, de menos a mas.
Se detiene en el primer nivel que se corte o se aparte demasiado del plan. No cambia nada del juego.
  ./py.sh src/aprendizaje/escalera.py          # revisa los planes y dice cuanto tardaria cada nivel; no mueve
  ./py.sh src/aprendizaje/escalera.py --go     # MUEVE EL ROBOT: brazo en PARK, SIN piezas negras, mano en la fuente"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import aprender as A

NIVELES = [(0.65, 0.9), (1.0, 0.8), (1.3, 0.7), (1.6, 0.6), (2.0, 0.6)]   # (rad/s, s de arranque y frenada); el juego usa 1,6
CASILLAS = ["e8", "a8", "h7"]                  # junto a la base y las dos esquinas con mas giro
MAX_DESVIO_CERCA, MAX_FRENO = 15.0, 0.8        # mm y grados: por encima no se sube mas


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--falso", action="store_true")
    ap.add_argument("--solo", type=float, help="probar un solo nivel (rad/s), p. ej. 1.3")
    ap.add_argument("--carpeta", default=str(A.AQUI / "datos" / f"escalera_{time.strftime('%Y%m%d_%H%M%S')}"))
    a = ap.parse_args()
    carpeta = Path(a.carpeta)
    niveles = [n for n in NIVELES if a.solo is None or n[0] == a.solo]
    if not niveles:
        ap.error(f"--solo debe ser uno de {[n[0] for n in NIVELES]}")
    alto = {c: A.altura_actual(c) for c in CASILLAS}
    planes = {(v, c): A.planificar(c, alto[c], v, r, 0.75, 0.3, tope_deg=125) for v, r in niveles for c in CASILLAS}
    if not (a.go or a.falso):
        for v, r in niveles:
            t = [len(planes[v, c]["q"]) / 100 for c in CASILLAS]
            print(f"{v:4.2f} rad/s ({np.degrees(v):3.0f} deg/s): ida, bajada y vuelta " + ", ".join(f"{c} {x:4.1f} s" for c, x in zip(CASILLAS, t)))
        print("COMPROBACION (sin mover). Anade --go para ejecutar.")
        return
    filas, mejor = [], None
    for v, r in niveles:
        limpio = True
        for c in CASILLAS:
            res = A.ejecutar(planes[v, c], carpeta / f"{int(v * 100):03d}_{c}", "--falso" if a.falso else None)
            filas.append(dict(v=v, rampa=r, casilla=c, **res))
            (carpeta / "resultados.json").write_text(json.dumps(filas, indent=1))
            print(f"{np.degrees(v):3.0f} deg/s {c}: {res['estado']:30s} {res['segundos']:4.1f} s | freno {res['freno_grados']:.2f} deg | temblor {res['rms_mm']:.2f} mm | "
                  f"se aparta {res['desvio_mm']:.0f} mm (junto a piezas {res['desvio_cerca_mm']:.0f}) | {res['temp_C']:.0f} C", flush=True)
            limpio = (res["estado"] == "completa" and res["en_park"] and res["freno_grados"] <= MAX_FRENO
                      and res["desvio_cerca_mm"] <= MAX_DESVIO_CERCA and res["temp_C"] < 48)
            if not limpio:
                break
        if not limpio:
            print("Paro la escalera aqui.")
            break
        mejor = (v, r)
    print(f"Nivel mas rapido limpio en las {len(CASILLAS)} casillas: " + (f"{np.degrees(mejor[0]):.0f} deg/s (v={mejor[0]}, rampa={mejor[1]})" if mejor else "ninguno"))


if __name__ == "__main__":
    main()
