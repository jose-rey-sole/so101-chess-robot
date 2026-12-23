#!/usr/bin/env python3
"""Modelo de friccion de una junta con las mediciones guardadas. NO toca el robot.   /usr/bin/python3 -I src/dinamica/friccion.py [hombro|codo|muneca]

  atraso = a*torque + b - d*(f0 + f1*|torque|)      d = +1 si llego bajando el angulo del hombro (desde +4 deg), -1 si subiendo
  torque = (atraso - b + d*f0) / (a + d*f1)         (el torque de gravedad en estas posturas es siempre negativo)"""
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
CUENTA, G = 360 / 4096, 9.81
JUNTA = sys.argv[1] if len(sys.argv) > 1 else "hombro"
ENSAYO, CLAVE, IDX = {"hombro": ("hombro", "shoulder_lift", 0), "codo": ("codo", "elbow_flex", 1), "muneca": ("codo", "wrist_flex", 2)}[JUNTA]
plan = json.loads((AQUI / f"plan_{ENSAYO}.json").read_text())
JZ = {p["medir"]["postura"]: (p["medir"]["jz_m"][IDX], p["medir"]["jz_eje"][IDX]) for p in plan["pasos"] if p["medir"]}

D = []
for corrida, arch in enumerate(sorted((AQUI / "datos").glob(f"{ENSAYO}_*.json"))):
    x = json.loads(arch.read_text())
    for m in x["medidas"]:
        h, i = m["juntas"][CLAVE], m["postura"]
        jz = JZ[i][0] + x["dist_mm"] / 1000 * JZ[i][1]
        D.append(dict(corrida=corrida, g=x["peso_g"], postura=i, d=m["desde"], L=(h["objetivo"] - h["pos"]) * CUENTA,
                      modelo=m["torque_modelo_Nm"][IDX], jz=jz, tau=m["torque_modelo_Nm"][IDX] + x["peso_g"] / 1000 * G * jz))

MODELOS = {"sin friccion": lambda t, d: [t, 1.0],
           "friccion constante": lambda t, d: [t, 1.0, -d],
           "friccion con la carga": lambda t, d: [t, 1.0, -d, -d * abs(t)]}


def ajustar(nombre, datos):
    A = np.array([MODELOS[nombre](r["tau"], r["d"]) for r in datos])
    c = np.linalg.lstsq(A, np.array([r["L"] for r in datos]), rcond=None)[0]
    a, b, f0, f1 = list(c) + [0.0] * (4 - len(c))
    return a, b, f0, f1


def estimar(c, r):
    a, b, f0, f1 = c
    den = a + r["d"] * f1
    if den < 0.3:              # con muy poca variacion de carga no se separan rigidez y friccion: no identificable (nan)
        return float("nan")
    return (r["L"] - b + r["d"] * f0) / den


def error_cruzado(nombre, clave):
    """Deja fuera un grupo entero (una corrida o una postura) y lo predice con el resto."""
    e = []
    for v in sorted({r[clave] for r in D}):
        c = ajustar(nombre, [r for r in D if r[clave] != v])
        e += [estimar(c, r) - r["tau"] for r in D if r[clave] == v]
    return np.array(e)


print(f"{JUNTA.upper()}: {len(D)} lecturas sueltas de {len({r['corrida'] for r in D})} corridas\n")
print("Error al estimar el torque con UNA sola lectura (Nm)")
print(f"{'modelo':24s} {'corrida no vista: RMS':>22s} {'max':>6s}   {'postura no vista: RMS':>22s} {'max':>6s}")
for n in MODELOS:
    a, b = error_cruzado(n, "corrida"), error_cruzado(n, "postura")
    print(f"{n:24s} {np.sqrt(np.mean(a**2)):22.3f} {np.abs(a).max():6.3f}   {np.sqrt(np.mean(b**2)):22.3f} {np.abs(b).max():6.3f}")

vacio = [r for r in D if r["g"] == 0]
for n in ("friccion constante", "friccion con la carga"):
    c = ajustar(n, vacio)
    print(f"\nAdivinar el peso ({n}), ajustado SOLO con las corridas sin peso: K = {1/np.radians(c[0]):.1f} Nm/rad, b {c[1]:+.3f} deg, f0 {c[2]:.3f} deg, f1 {c[3]:.3f} deg/Nm")
    print(f"{'real':>6s} {'llegando subiendo':>20s} {'llegando bajando':>20s}   (5 posturas: media +- desviacion, en gramos)")
    for corrida in sorted({r["corrida"] for r in D if r["g"] > 0}):
        rs = [r for r in D if r["corrida"] == corrida]
        txt = []
        for d in (-1, 1):
            g = np.array([(estimar(c, r) - r["modelo"]) / (G * r["jz"]) * 1000 for r in rs if r["d"] == d])
            txt.append(f"{g.mean():8.0f} +- {g.std(ddof=1):3.0f}")
        print(f"{rs[0]['g']:6.0f} {txt[0]:>20s} {txt[1]:>20s}")

c = ajustar("friccion con la carga", D)
print(f"\nMODELO FINAL (todas las corridas): K {1/np.radians(c[0]):.1f} Nm/rad | a {c[0]:.3f} deg/Nm, b {c[1]:+.3f}, f0 {c[2]:.3f}, f1 {c[3]:.3f}")
print("friccion en torque:", " | ".join(f"a {t:.1f} Nm de carga: +-{(c[2] + c[3]*t)/c[0]:.2f}" for t in (0.25, 0.8, 1.45)))
res = np.array([estimar(c, r) - r["tau"] for r in D])
print("sesgo que queda por postura (Nm):", [round(float(np.mean([e for e, r in zip(res, D) if r["postura"] == p])), 3) for p in sorted(JZ)])
(AQUI / f"modelo_{JUNTA}.json").write_text(json.dumps(dict(a_deg_por_Nm=c[0], b_deg=c[1], f0_deg=c[2], f1_deg_por_Nm=c[3], gananciasPDI=[32, 32, 0]), indent=1))
