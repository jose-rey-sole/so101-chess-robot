#!/usr/bin/env python3
"""Modelo de gravedad de hombro, codo y muneca con Pinocchio y las mediciones guardadas. NO toca el robot.
  /usr/bin/python3 src/dinamica/gravedad.py

1. Rigidez por junta SOLO con la diferencia (con peso - sin peso): no depende de las masas del CAD.
2. Torque medido sin peso = atraso medio de las dos llegadas / rigidez (se asume atraso cero con torque cero).
3. Se compara con el CAD y se intenta corregir masas y centros de masa (regresor de Pinocchio, prior en el CAD),
   validando SIEMPRE con una postura que no entro en el ajuste. Si no mejora, no se adopta."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path += ["/opt/ros/humble/local/lib/python3.10/dist-packages", "/opt/ros/humble/lib/python3.10/site-packages"]
import pinocchio as pin  # noqa: E402

AQUI = Path(__file__).resolve().parent
MJCF = Path(__file__).resolve().parents[2] / "hardware/model/so101_robonine.xml"
CUENTA, G = 360 / 4096, 9.81
model = pin.buildModelFromMJCF(str(MJCF)); data = model.createData()
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IQ = [model.joints[model.getJointId(n)].idx_q for n in ARM]
IV = [model.joints[model.getJointId(n)].idx_v for n in ARM]
# junta -> (ensayo donde se movio desde los dos lados, nombre en los datos, indice en torque/jz)
JUNTAS = {"hombro": ("hombro", "shoulder_lift", 0), "codo": ("codo", "elbow_flex", 1), "muneca": ("codo", "wrist_flex", 2)}


def q_de(grados):
    q = pin.neutral(model)
    q[IQ] = np.radians([0, *grados, 0])
    return q


def atrasos(archivo, clave):
    """{postura: (atraso medio de las dos llegadas en deg, medida)}"""
    x = json.loads(archivo.read_text())
    v = {}
    for m in x["medidas"]:
        h = m["juntas"][clave]
        v.setdefault(m["postura"], []).append(((h["objetivo"] - h["pos"]) * CUENTA, m))
    return x, {i: (float(np.mean([a for a, _ in l])), l[0][1]) for i, l in v.items() if len(l) == 2}


filas, rigidez = [], {}
print("junta    a (deg/Nm) por cada pasada con peso     media   ->  K (Nm/rad)")
for nombre, (ensayo, clave, idx) in JUNTAS.items():
    archivos = sorted((AQUI / "datos").glob(f"{ensayo}_*.json"))
    vacios = [atrasos(a, clave)[1] for a in archivos if a.name.endswith("_0g.json")]
    base = {i: float(np.mean([v[i][0] for v in vacios])) for i in vacios[0]}
    pendientes = []
    for a in archivos:
        x, v = atrasos(a, clave)
        if x["peso_g"] == 0:
            continue
        d_tau = np.array([x["peso_g"] / 1000 * G * v[i][1]["jz_m"][idx] for i in sorted(v)])
        d_atraso = np.array([v[i][0] - base[i] for i in sorted(v)])
        pendientes.append(float(d_atraso @ d_tau / (d_tau @ d_tau)))
    a_w = float(np.mean(pendientes))
    rigidez[nombre] = a_w
    print(f"{nombre:8s} {' '.join(f'{p:.3f}' for p in pendientes):38s} {a_w:.3f}   ->  {1 / np.radians(a_w):.1f}")
    info = vacios[0]
    for i in sorted(base):
        filas.append(dict(junta=nombre, idx=idx, postura=(ensayo, i), grados=info[i][1]["grados"], medido=base[i] / a_w, cad=info[i][1]["torque_modelo_Nm"][idx]))

res_cuenta = {n: CUENTA / a for n, a in rigidez.items()}
print("\n1 cuenta del encoder equivale a:", ", ".join(f"{n} {v:.3f} Nm" for n, v in res_cuenta.items()))
print(f"\n{'junta':8s} {'torque CAD':>10s} {'medido':>8s} {'dif':>7s}   (5 posturas)")
for n in JUNTAS:
    f = [r for r in filas if r["junta"] == n]
    cad, med = np.array([r["cad"] for r in f]), np.array([r["medido"] for r in f])
    for r in f:
        print(f"{n:8s} {r['cad']:10.3f} {r['medido']:8.3f} {r['medido'] - r['cad']:+7.3f}")
    print(f"{'':8s} -> escala medido/CAD {med @ cad / (cad @ cad):.2f} | dif media {np.mean(med - cad):+.3f} | RMS {np.sqrt(np.mean((med - cad) ** 2)):.3f} Nm\n")

# --- correccion de masas y centros de masa ---
cuerpos = [model.getJointId(n) for n in ("shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]
cols, prior = [], []
for j in cuerpos:
    base_col = 10 * (j - 1)
    masa = model.inertias[j].mass
    cols += [base_col, base_col + 1, base_col + 2, base_col + 3]          # m, m*cx, m*cy, m*cz
    prior += [0.2 * masa, masa * 0.015, masa * 0.015, masa * 0.015]        # incertidumbre creida: 20 % de masa, 15 mm de centro
prior = np.array(prior)


def Y_de(r):
    cero = np.zeros(model.nv)
    Y = pin.computeJointTorqueRegressor(model, data, q_de(r["grados"]), cero, cero)
    return Y[IV[1 + r["idx"]], cols]


def ajustar(sel):
    sig = np.array([max(res_cuenta[r["junta"]], 0.04) for r in sel])
    A = np.array([Y_de(r) for r in sel]) * prior / sig[:, None]
    b = np.array([r["medido"] - r["cad"] for r in sel]) / sig
    z = np.linalg.solve(A.T @ A + np.eye(len(cols)), A.T @ b)             # minimos cuadrados con prior en el CAD
    return z * prior


e_cad, e_aj = [], []
for p in sorted({r["postura"] for r in filas}):
    d = ajustar([r for r in filas if r["postura"] != p])
    for r in (r for r in filas if r["postura"] == p):
        e_cad.append((r["junta"], r["cad"] - r["medido"]))
        e_aj.append((r["junta"], r["cad"] + Y_de(r) @ d - r["medido"]))
print("Error en una postura NO usada en el ajuste (RMS, Nm)")
print(f"{'junta':8s} {'CAD':>7s} {'corregido':>10s}")
rms = lambda L, n: np.sqrt(np.mean([e ** 2 for j, e in L if n in (j, 'todas')]))
for n in (*JUNTAS, "todas"):
    print(f"{n:8s} {rms(e_cad, n):7.3f} {rms(e_aj, n):10.3f}")

d = ajustar(filas)
print("\nCorreccion ajustada con todo (masa en g, centro en g*mm):")
for k, j in enumerate(cuerpos):
    dm, mc = d[4 * k], d[4 * k + 1:4 * k + 4]
    print(f"  cuerpo movido por {model.names[j]:14s} masa CAD {model.inertias[j].mass * 1000:5.0f} g, cambio {dm * 1000:+5.0f} g | momento {np.round(mc * 1e6).astype(int).tolist()}")
(AQUI / "modelo_gravedad.json").write_text(json.dumps(dict(a_deg_por_Nm=rigidez, correccion=dict(columnas=cols, delta=d.tolist()),
                                                          rms_postura_no_vista=dict(cad=float(rms(e_cad, "todas")), corregido=float(rms(e_aj, "todas")))), indent=1))

# --- explicaciones mas simples de la misma diferencia, con la misma validacion (postura no vista) ---
def simple(tipo, sel, r):
    if tipo == "un desfase comun":
        return r["cad"] + np.mean([s["medido"] - s["cad"] for s in sel])
    if tipo == "desfase por junta":
        return r["cad"] + np.mean([s["medido"] - s["cad"] for s in sel if s["junta"] == r["junta"]])
    f = [s for s in sel if s["junta"] == r["junta"]]                       # escala por junta
    cad = np.array([s["cad"] for s in f]); med = np.array([s["medido"] for s in f])
    return r["cad"] * (med @ cad / (cad @ cad))


print("\nExplicaciones alternativas, error en postura no vista (RMS, Nm)")
print(f"{'modelo':34s} {'parametros':>10s} {'RMS':>7s}")
tabla = [("CAD sin tocar", 0, rms(e_cad, "todas"))]
for tipo, n in (("un desfase comun", 1), ("desfase por junta", 3), ("escala por junta", 3)):
    e = [simple(tipo, [s for s in filas if s["postura"] != r["postura"]], r) - r["medido"] for r in filas]
    tabla.append(("CAD + " + tipo if tipo != "escala por junta" else "CAD x " + tipo, n, np.sqrt(np.mean(np.square(e)))))
tabla.append(("masas y centros corregidos", len(cols), rms(e_aj, "todas")))
for n, p, v in tabla:
    print(f"{n:34s} {p:10d} {v:7.3f}")
print("desfase comun ajustado: %+.3f Nm = %+.2f cuentas" % (np.mean([r["medido"] - r["cad"] for r in filas]), np.mean([(r["medido"] - r["cad"]) / res_cuenta[r["junta"]] for r in filas])))

# decision: gana la explicacion mas simple; las masas del CAD NO se tocan
desfase = float(np.mean([r["medido"] - r["cad"] for r in filas]))
(AQUI / "modelo_gravedad.json").write_text(json.dumps(dict(
    adoptado="gravedad del CAD + desfase comun (torque_medido = torque_cad + desfase_Nm)", desfase_Nm=desfase, a_deg_por_Nm=rigidez,
    rms_postura_no_vista={n: float(v) for n, _, v in tabla}), indent=1))
