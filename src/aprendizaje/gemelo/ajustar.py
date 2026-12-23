#!/usr/bin/env python3
"""Ajusta la dinamica de cada junta (con juego de engranajes) a las grabaciones del robot y la examina con las que no uso.
  env -u PYTHONPATH OMP_NUM_THREADS=1 /usr/bin/python3 ajustar.py [--curva]"""
import json
import sys
import time
from pathlib import Path

import numpy as np
# el scipy del sistema no funciona con este numpy: se usa el del entorno del juego
pass  # scservo_sdk / paquetes: se instalan con pip (ver requirements.txt)
from scipy.optimize import least_squares
sys.path.pop(0)

import comun_gemelo as C

PESO_VIB = 3.0                           # la parte rapida (vibracion) pesa mas que el error lento


def previo():
    p = json.loads((C.K.AQUI / "modelo_p10d48.json").read_text())["parametros"]
    return np.array([[p[a].get(n, 0.0) for n in C.NOMBRES] for a in C.K.ARM])


def rangos(p0, junta=1):
    """Rango fisico de cada parametro alrededor del modelo medido con trayectorias de excitacion. Con datos de juego
    (orden con realimentacion) varios no se pueden separar: libres, la base se iba a 92 ms de retraso y se desbocaba."""
    d = dict(zip(C.NOMBRES, p0))
    r = dict(a=(0.7 * d["a"], 1.4 * d["a"]), Td=(0.0, 0.05), J=(max(d["J"] - 0.02, 0.0), max(d["J"], 0.0) + 0.03),
             B=(0.0, max(3 * d["B"], 1.0)), F=(0.0, 2 * d["F"] + 0.1), G=(0.0, 2 * d["G"] + 0.1), o=(d["o"] - 0.1, d["o"] + 0.1),
             delta=(np.radians(0.05), np.radians(3.0)), Du=(-0.3, max(d["Du"], 0.0) + 0.3), S=(0.0, 1.0), vs=(0.05, 0.5),
             zm=(0.0, np.radians(1.0)))
    if junta == 0:          # la base no carga peso: sin barridos no se podia determinar; con ellos se le deja mas margen
        r.update(a=(0.3 * d["a"], 2.0 * d["a"]), J=(0.0, 0.08), Du=(-0.5, 2.0), S=(0.0, 2.0), vs=(0.02, 1.0), F=(0.0, 0.6),
                 delta=(np.radians(0.05), np.radians(6.0)), zm=(0.0, np.radians(1.5)), B=(0.0, 4.0))
    lo, hi = (np.array([r[n][i] for n in C.NOMBRES]) for i in (0, 1))
    return lo, hi


def residuo(p, j, juego, real_rapida, p0, ancho):
    out = []
    for D, rr in zip(juego, real_rapida):
        s = C.simular(D, j, p)
        e = s - D["q"][:, j]
        n = np.ones(31) / 31
        sr = s - np.convolve(np.pad(s, 15, mode="edge"), n, mode="valid")
        out.append(e[::2]); out.append(PESO_VIB * (sr - rr)[::2])
    out = np.concatenate(out)
    # tirar hacia el modelo medido: apartarse un rango entero cuesta como 0,1 grados de error en todos los datos
    return np.r_[out, np.sqrt(len(out)) * np.radians(0.1) * (p - p0) / ancho]


def ajustar(juego, arranques=4, semilla=0):
    rng = np.random.default_rng(semilla)
    rr = [C.rapida(D["q"]) for D in juego]
    base = previo()
    P = np.empty((5, len(C.NOMBRES)))
    for j in range(5):
        lo, hi = rangos(base[j], j)
        p0 = np.clip(base[j], lo, hi)
        mejor = None
        for i in range(arranques):
            x0 = p0 if i == 0 else lo + rng.random(len(lo)) * (hi - lo)
            x0 = np.clip(x0, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
            r = least_squares(residuo, x0, bounds=(lo, hi), x_scale=hi - lo, args=(j, juego, [x[:, j] for x in rr], p0, hi - lo),
                              loss="soft_l1", f_scale=np.radians(0.5), max_nfev=60, diff_step=1e-3)
            if mejor is None or r.cost < mejor.cost:
                mejor = r
        P[j] = mejor.x
    return P


def fila(nombre, m):
    print(f"{nombre:34s} error punta {m['error_medio_mm']:5.2f} mm (p95 {m['error_p95_mm']:5.2f}) | vibracion {m['vib_sim_mm']:.2f} vs real "
          f"{m['vib_real_mm']:.2f} mm | correlacion {m['correlacion']:.2f} | peores momentos acertados {100 * m['peores_detectadas']:.0f} %")


def main():
    t0 = time.time()
    train, test = C.cargar()
    print(f"ajuste: {len(train)} movimientos ({sum(len(D['q']) for D in train) / 6000:.1f} min) | examen: {len(test)} "
          f"({sum(len(D['q']) for D in test) / 6000:.1f} min): {[D['nombre'][-6:] for D in test]}")
    predictor = lambda P: lambda D: np.array([C.simular(D, j, P[j]) for j in range(5)]).T
    base = previo()
    P = ajustar(train)
    res = dict(orden_tal_cual=C.medidas(test, lambda D: D["u"]), modelo_anterior=C.medidas(test, predictor(base)),
               gemelo_nuevo=C.medidas(test, predictor(P)))
    for k, m in res.items():
        fila(k, m)
    sin = P.copy(); sin[:, C.NOMBRES.index("zm")] = 0
    res["nuevo_sin_juego"] = C.medidas(test, predictor(sin)); fila("nuevo_sin_juego (solo quitandolo)", res["nuevo_sin_juego"])
    if "--curva" in sys.argv:
        print("--- cuanto mejora con mas datos (mismo examen)")
        rng = np.random.default_rng(1); orden = rng.permutation(len(train))
        res["curva"] = []
        for n in (4, 9, 18, len(train)):
            Pn = P if n == len(train) else ajustar([train[i] for i in orden[:n]], arranques=3)
            m = C.medidas(test, predictor(Pn)); res["curva"].append(dict(movimientos=n, **m)); fila(f"ajustado con {n} movimientos", m)
    (C.AQUI / "parametros.json").write_text(json.dumps(dict(nombres=C.NOMBRES, juntas=C.K.ARM, P=P.tolist(), examen=res,
                                                            movimientos=len(train), fecha=time.strftime("%F %H:%M")), indent=1))
    print("juego estimado por junta (grados):", [round(float(np.degrees(x)), 2) for x in P[:, C.NOMBRES.index("zm")] * 2])
    print(f"listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
