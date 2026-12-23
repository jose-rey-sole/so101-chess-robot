#!/usr/bin/env python3
"""Aprendizaje iterativo (ILC) de UN movimiento: se repite, se mide cuanto se aparto del plan y se corrige la referencia
que sigue Slotine-Li para la vez siguiente. El plan, los choques y el control no cambian; solo la referencia.
  env -u PYTHONPATH /usr/bin/python3 ilc.py plan.npz carpeta [--gemelo] [--iter 6] [--ganancia 0.5] [--adelanto 7]
Sin --gemelo MUEVE EL ROBOT: brazo en PARK, tablero libre, mano en la fuente."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dinamica"))
import curso as K                     # noqa: E402
from control_run import a_rad         # noqa: E402

# solo se aprende lo mas lento que 3,5 Hz. Tope por junta (grados): la base es la que mas atraso trae (122 de 200 cuentas
# en las jugadas reales a 74 deg/s), asi que se le deja corregir menos para no acercarse a la guarda de atraso
CORTE_HZ, TOPE = 3.5, np.radians([2.0, 4.0, 4.0, 4.0, 4.0])


def pasabajo(x, corte=CORTE_HZ):
    """filtro sin desfase (en frecuencia) por columnas"""
    n = len(x)
    y = np.vstack([np.repeat(x[:1], 200, 0), x, np.repeat(x[-1:], 200, 0)])
    f = np.fft.rfftfreq(len(y), 0.01)
    return np.fft.irfft(np.fft.rfft(y, axis=0) / (1 + (f / corte) ** 8)[:, None], len(y), axis=0)[200:200 + n]


def mascara(plan):
    """1 mientras el plan se mueve, 0 en las paradas (ahi ya corrige el control en reposo), con rampas de 0,3 s"""
    v = np.abs(np.gradient(plan, 0.01, axis=0)).max(1)
    m = np.convolve((v > np.radians(2)).astype(float), np.ones(30) / 30, mode="same")
    return np.clip(m, 0, 1)


def medir(carpeta, plan):
    x = np.load(sorted(carpeta.glob("curso_fino_*.npz"))[-1])
    k = x["k"]
    q = np.array([a_rad(a) for a in x["lectura"][:, :, 0]])
    e = np.zeros_like(plan); e[k] = q - plan[k]
    R = K.Rigido()
    J = [R.punta(plan[i], np.zeros(5))[2] for i in range(0, len(plan), 10)]
    mm = lambda d: np.array([np.linalg.norm(J[i // 10] @ d[i]) for i in range(len(d))]) * 1000
    n = np.ones(31) / 31
    rapida = e - np.array([np.convolve(np.pad(e[:, j], 15, mode="edge"), n, mode="valid") for j in range(5)]).T
    m = mascara(plan) > 0.5
    desvio, temblor = mm(e)[m], mm(rapida)[m]
    return e, dict(desvio_mm=float(desvio.mean()), desvio_p95_mm=float(np.percentile(desvio, 95)),
                   temblor_mm=float(np.sqrt((temblor ** 2).mean())))


def correr(plan_archivo, plan, c, carpeta, gemelo):
    carpeta.mkdir(parents=True, exist_ok=True)
    np.savez(carpeta / "correccion.npz", c=c)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(["/usr/bin/python3", str(AQUI / "ensayo.py"), str(plan_archivo), str(carpeta), "--correccion", str(carpeta / "correccion.npz")]
                       + (["--gemelo"] if gemelo else []), capture_output=True, text=True, env=env)
    (carpeta / "salida.txt").write_text(p.stdout + p.stderr)
    linea = [l for l in p.stdout.splitlines() if l.startswith("RESULTADO ")]
    if p.returncode or not linea:
        raise SystemExit("ENSAYO FALLIDO, paro todo (el brazo puede quedar sostenido):\n" + (p.stdout + p.stderr)[-800:])
    r = json.loads(linea[0][10:])
    e, m = medir(carpeta, plan)
    return e, {**r, **m}


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("plan"); ap.add_argument("carpeta")
    ap.add_argument("--gemelo", action="store_true")
    ap.add_argument("--iter", type=int, default=6)
    ap.add_argument("--ganancia", type=float, default=0.4)
    ap.add_argument("--adelanto", type=int, default=6, help="muestras de 10 ms que tarda la orden en notarse")
    a = ap.parse_args()
    plan = np.load(a.plan)["q"]; base = Path(a.carpeta); masc = mascara(plan)[:, None]
    filas = []

    def uno(nombre, c):
        e, r = correr(a.plan, plan, c, base / nombre, a.gemelo)
        filas.append(dict(nombre=nombre, **r)); (base / "resultados.json").write_text(json.dumps(filas, indent=1))
        print(f"{nombre:16s} {r['estado']:28s} temblor {r['temblor_mm']:.2f} mm | se aparta {r['desvio_mm']:.2f} mm (p95 {r['desvio_p95_mm']:.2f}) | "
              f"freno {r['freno_grados']:.2f} deg | {r['temp_C']:.0f} C", flush=True)
        if r["estado"] != "completa" or not r["en_park"] or r["temp_C"] >= 48:
            raise SystemExit("Paro aqui (corte, brazo fuera de PARK o caliente).")
        return e, r

    cero = np.zeros_like(plan)
    c, mejor_c, mejor = cero, cero, None
    sin = []
    for i in range(2):                                      # dos pasadas sin aprender: referencia y ruido
        e, r = uno(f"sin_{i + 1}", cero); sin.append(r)
    for i in range(a.iter):
        d = np.roll(e, -a.adelanto, axis=0); d[-a.adelanto:] = 0
        c = np.clip(pasabajo(c - a.ganancia * d) * masc, -TOPE, TOPE)
        e, r = uno(f"aprende_{i + 1}", c)
        nota = r["desvio_mm"] + 2 * r["temblor_mm"]            # el temblor pesa el doble
        if mejor is None or nota < mejor:
            mejor, mejor_c = nota, c
        if r["temblor_mm"] > 1.25 * np.mean([x["temblor_mm"] for x in sin]) or r["freno_grados"] > max(0.7, 1.2 * max(x["freno_grados"] for x in sin)):
            print("Empieza a temblar mas: dejo de aprender."); break
    np.savez(base / "aprendido.npz", c=mejor_c)
    # comprobacion final intercalada, para que la deriva no cuente como mejora
    con, sin2 = [], []
    for i in range(3):
        sin2.append(uno(f"final_sin_{i + 1}", cero)[1]); con.append(uno(f"final_con_{i + 1}", mejor_c)[1])
    for k, n in (("temblor_mm", "temblor"), ("desvio_mm", "se aparta del plan"), ("desvio_p95_mm", "peores desvios (p95)")):
        s, c_ = [x[k] for x in sin2], [x[k] for x in con]
        print(f"RESUMEN {n:22s} sin {np.mean(s):.2f} mm ({min(s):.2f}-{max(s):.2f}) | con lo aprendido {np.mean(c_):.2f} mm ({min(c_):.2f}-{max(c_):.2f}) | {100 * (np.mean(c_) / np.mean(s) - 1):+.0f} %")
    print(f"correccion maxima aprendida: {np.degrees(np.abs(mejor_c).max()):.2f} grados")


if __name__ == "__main__":
    main()
