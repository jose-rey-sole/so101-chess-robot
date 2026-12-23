#!/usr/bin/env python3
"""Compara en SIMULACION los controladores del curso sobre el modelo identificado. NO toca el robot.
  PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 src/dinamica/control_comparar.py

Todos mandan POSICION (la unica entrada del servo). Torque deseado -> orden con la rigidez identificada: u = q + a*tau.
La planta simulada NO es la del controlador: parametros perturbados, carga desconocida, retardo distinto, encoder cuantizado y ruido calibrado con la
repetibilidad medida. Simplificacion (para simular en lote): M, C, g se evaluan sobre la referencia (el error es de pocos grados)."""
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

AQUI = Path(__file__).resolve().parent
model = pin.buildModelFromMJCF(str(Path(__file__).resolve().parents[2] / "hardware/model/so101_robonine.xml"))
model.armature = np.zeros(model.nv); data = model.createData()
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IQ = [model.joints[model.getJointId(n)].idx_q for n in ARM]; IV = [model.joints[model.getJointId(n)].idx_v for n in ARM]
JR = model.getJointId("wrist_roll"); TCP = np.array(json.loads((AQUI / "tcp_en_junta.json").read_text()))
MOD = json.loads((AQUI / "modelo_mejorado.json").read_text())["parametros"]
M0 = {k: np.array([MOD[a][k] for a in ARM]) for k in MOD[ARM[0]]}
DT, SUB, CUENTA = 0.01, 4, 2 * np.pi / 4096
h = DT / SUB
LIM = np.radians(4.0)                                   # tope de toda correccion en linea (el mismo que habra en el robot)
REPETIBILIDAD_DEG = np.array([0.15, 0.08, 0.07, 0.065, 0.095])      # medida: diferencia RMS entre dos pasadas iguales


J_PISO = np.array([-0.008, -0.008, -0.007, -0.001, 0.0018])     # para que M+J sea siempre positiva (la inercia del giro es casi nula)


def preparar(nombre, r=None):
    """Terminos del modelo a lo largo de la referencia."""
    r = np.load(AQUI / f"ref_{nombre}.npz") if r is None else r
    q = r["q"]; n = len(q)
    v = np.gradient(q, DT, axis=0); a = np.gradient(v, DT, axis=0)
    P = dict(q=q, v=v, a=a, quieto=r["quieto"], play_raw=r["play_raw"])
    Q, V = pin.neutral(model), np.zeros(model.nv)
    for k_ in ("M", "nle", "g", "Jz", "Jtcp"):
        P[k_] = None
    Ms, nle, g, Jt = np.empty((n, 5, 5)), np.empty((n, 5)), np.empty((n, 5)), np.empty((n, 3, 5))
    for k in range(n):
        Q[IQ], V[IV] = q[k], v[k]
        Mk = pin.crba(model, data, Q); Ms[k] = (np.triu(Mk) + np.triu(Mk, 1).T)[np.ix_(IV, IV)]
        nle[k] = pin.nonLinearEffects(model, data, Q, V)[IV]
        g[k] = pin.computeGeneralizedGravity(model, data, Q)[IV]
        pin.computeJointJacobians(model, data, Q); pin.forwardKinematics(model, data, Q)
        J = pin.getJointJacobian(model, data, JR, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        r_w = data.oMi[JR].rotation @ TCP
        Jt[k] = (J[:3] + np.cross(J[3:].T, r_w).T)[:, IV]
    P.update(M=Ms, nle=nle, g=g, Jtcp=Jt, Jz=Jt[:, 2, :])
    # sentido de la friccion segun la referencia (con memoria al detenerse)
    s = np.zeros((n, 5))
    for k in range(1, n):
        s[k] = np.clip(s[k - 1] + (q[k] - q[k - 1]) / np.radians(0.25), -1, 1)
    P["s"] = s
    # orden anticipada por dinamica inversa y version "solo gravedad"
    m = M0
    roce = (m["F"] + m["G"] * np.abs(g)) * (1 + m["S"] * np.exp(-((v / m["vs"]) ** 2))) * s
    tau = np.einsum("kij,kj->ki", Ms, a) + m["J"] * a + nle + m["B"] * v + roce + m["o"]
    t = np.arange(n) * DT
    adelantar = lambda x: np.array([np.interp(t + m["Td"][j], t, x[:, j]) for j in range(5)]).T
    P["uff"] = adelantar(q + m["a"] * tau - m["a"] * m["Du"] * v)
    P["ug"] = q + m["a"] * g
    return P


def plantas(rng, n, carga):
    p = {k: np.tile(v, (n, 1)) for k, v in M0.items()}
    for k, amp in (("a", 0.10), ("J", 0.5), ("B", 0.25), ("F", 0.3), ("G", 0.3), ("S", 0.3)):
        p[k] = p[k] * rng.uniform(1 - amp, 1 + amp, (n, 5))
    p["J"] = np.maximum(p["J"], J_PISO)
    p["Td"] = np.clip(p["Td"] + rng.uniform(-0.01, 0.01, (n, 5)), 0, 0.1)
    p["o"] = p["o"] + rng.uniform(-0.04, 0.04, (n, 5))
    p["carga"] = rng.uniform(*carga, n)[:, None]
    return p


def simular(P, pl, ctrl, gan, sigma, semilla=0, vector=False):
    """Lazo cerrado en lote. pl: parametros (B,5); gan: ganancias (B,). -> error de la punta (muestras, B) en mm."""
    B, n = len(pl["a"]), len(P["q"])
    rng = np.random.default_rng(semilla)
    q = np.tile(P["q"][0], (B, 1)); v = np.zeros((B, 5)); z = np.zeros((B, 5))
    LARGO = 16
    cola = np.tile(P["q"][0] if ctrl == "ik" else P["uff"][0], (LARGO, B, 1))
    ret = pl["Td"] / DT
    i0 = np.clip(LARGO - 1 - ret, 0, LARGO - 1); lo = np.floor(i0).astype(int); w = i0 - lo; hi = np.minimum(lo + 1, LARGO - 1)
    bb, jj = np.arange(B)[:, None], np.arange(5)[None, :]
    integral = np.zeros((B, 5)); previo = q.copy(); vm = np.zeros((B, 5)); dist = np.zeros((B, 5)); theta = np.zeros((B, 11)); u_prev = cola[-1].copy()
    G_ = {k: np.asarray(x, float)[:, None] for k, x in gan.items()}
    err = np.empty((n, B)); ev = np.empty((n, B, 3)) if vector else None; eq = np.empty((n, B, 5)) if vector else None; quieto_n = np.zeros((B, 5))
    rho = np.exp(-DT / 0.2)
    a0 = M0["a"]
    for k in range(n):
        qm = np.round(q / CUENTA) * CUENTA                                   # encoder
        vm = 0.6 * vm + 0.4 * (qm - previo) / DT; previo = qm
        e = P["q"][k] - qm; de = P["v"][k] - vm
        viva = np.abs(e) > 1.2 * CUENTA
        if ctrl == "ik":
            u = np.tile(P["q"][k], (B, 1))
        elif ctrl == "ik_i":                                                 # lo que habia: seguir la referencia y acumular el error
            integral = np.clip(integral + G_["ki"] * e * DT * viva, -LIM, LIM)
            u = P["q"][k] + np.clip(G_["kp"] * e + integral, -LIM, LIM)
        elif ctrl == "pdg":                                                  # PD + compensacion de gravedad
            u = P["ug"][k] + np.clip(G_["kp"] * e + G_["kd"] * de, -LIM, LIM)
        elif ctrl == "dinv":                                                 # dinamica inversa (torque calculado) + PID
            integral = np.clip(integral + G_["ki"] * e * DT * viva, -LIM, LIM)
            u = P["uff"][k] + np.clip(G_["kp"] * e + G_["kd"] * de + integral, -LIM, LIM)
        elif ctrl == "dinv2":                                                # igual, con ganancias aparte en muneca/giro y reposo sin cazar
            grupo = np.array([0, 0, 0, 1, 1])
            kp = np.where(grupo, G_["kp2"], G_["kp"]); kd = np.where(grupo, G_["kd2"], G_["kd"]); ki = np.where(grupo, G_["ki2"], G_["ki"])
            parada = np.abs(P["v"][k]).max() < 1e-3
            quieto_n = np.where(parada & (np.abs(e) <= 3.0 * CUENTA), quieto_n + 1, 0)
            dormida = quieto_n > 15                                           # asentada: no integra ni deriva
            integral = np.clip(integral + ki * e * DT * (viva & ~dormida), -LIM, LIM)
            u = P["uff"][k] + np.clip(kp * e + np.where(dormida, 0.0, kd * de) + integral, -LIM, LIM)
        elif ctrl == "smc":                                                  # robusto: superficie deslizante con saturacion suave
            s = de + G_["lam"] * e
            u = P["uff"][k] + np.clip(a0 * (G_["kd"] * s + G_["rho"] * np.clip(s / G_["phi"], -1, 1)), -LIM, LIM)
        elif ctrl == "adapt":                                                # Slotine-Li: carga, friccion y offset estimados en linea
            s = de + G_["lam"] * e
            s_ad = np.where(viva | (np.abs(de) > 0.05), s, 0.0)
            Ym = 9.81 * P["Jz"][k]                                           # torque por kg de carga en el TCP
            fr = P["s"][k]
            theta[:, 0] = np.clip(theta[:, 0] + DT * G_["gm"][:, 0] * (s_ad @ Ym), 0, 0.25)
            theta[:, 1:6] = np.clip(theta[:, 1:6] + DT * G_["gf"] * fr * s_ad, -0.3, 0.3)
            theta[:, 6:11] = np.clip(theta[:, 6:11] + DT * G_["go"] * s_ad, -0.3, 0.3)
            tau_ad = theta[:, :1] * Ym + theta[:, 1:6] * fr + theta[:, 6:11] + G_["kd"] * s
            u = P["uff"][k] + np.clip(a0 * tau_ad, -LIM, LIM)
        u = np.round(u / CUENTA) * CUENTA
        cola = np.roll(cola, -1, axis=0); cola[-1] = u
        ud = (1 - w) * cola[lo, bb, jj] + w * cola[hi, bb, jj]
        du = (u - u_prev) / DT; u_prev = u
        dist = rho * dist + np.sqrt(1 - rho ** 2) * sigma * rng.standard_normal((B, 5))
        g, Jz = P["g"][k], P["Jz"][k]
        g_tot = g + pl["carga"] * 9.81 * Jz
        extra = P["nle"][k] - g + g_tot + pl["o"] + dist
        Fr = (pl["F"] + pl["G"] * np.abs(g_tot))
        H = P["M"][k][None] + pl["J"][:, None, :] * np.eye(5)
        for _ in range(SUB):
            Fv = Fr * (1 + pl["S"] * np.exp(-((v / pl["vs"]) ** 2)))
            z = np.clip(z + h * v / pl["delta"], -1, 1)
            amort = pl["B"] + np.where(np.abs(z) < 0.999, h * Fv / pl["delta"], 0.0)
            tau = (ud - q) / pl["a"] + pl["Du"] * du - extra - Fv * z
            A = H + h * amort[:, None, :] * np.eye(5)
            v = np.linalg.solve(A, (np.einsum("bij,bj->bi", H, v) + h * tau)[..., None])[..., 0]
            q = q + h * v
        err[k] = np.linalg.norm((q - P["q"][k]) @ P["Jtcp"][k].T, axis=1) * 1000
        if vector:
            ev[k] = (q - P["q"][k]) @ P["Jtcp"][k].T * 1000; eq[k] = np.degrees(q - P["q"][k])
    return (err, ev, eq) if vector else err


def calibrar_ruido(P):
    """Ajusta el ruido para que dos pasadas simuladas difieran como el robot real."""
    pl = {k: np.tile(v, (2, 1)) for k, v in M0.items()}; pl["carga"] = np.zeros((2, 1)); pl["J"] = np.maximum(pl["J"], J_PISO)
    sigma = np.full(5, 0.05)
    for _ in range(4):
        Q = []
        n = len(P["q"]); qs = np.zeros((n, 2, 5))
        guardado = P["Jtcp"]
        dif = np.zeros(5)
        for j in range(5):                                   # Jacobiano trampa: la "punta" devuelve el error de la junta j
            J = np.zeros((n, 3, 5)); J[:, 0, j] = 1
            P["Jtcp"] = J
            # dos pasadas con la misma planta y distinto ruido (columnas del lote)
            e = simular(P, pl, "ik", {}, sigma, semilla=3)
            dif[j] = np.degrees(np.sqrt(np.mean((e[:, 0] - e[:, 1]) ** 2)) / 1000)
        P["Jtcp"] = guardado
        sigma = np.clip(sigma * REPETIBILIDAD_DEG / np.maximum(dif, 1e-3), 0.005, 0.6)
    return sigma


ESPACIOS = dict(ik_i=dict(kp=(0, 1.0), ki=(0.3, 8)), pdg=dict(kp=(0, 2.0), kd=(0, 0.06)), dinv=dict(kp=(0, 2.0), kd=(0, 0.06), ki=(0, 8)),
                smc=dict(lam=(3, 30), kd=(0, 1.5), rho=(0, 0.4), phi=(0.1, 1.5)), adapt=dict(lam=(3, 30), kd=(0, 1.5), gm=(0, 0.5), gf=(0, 3.0), go=(0, 3.0)))
NOMBRES = dict(ik="Cinematica inversa sola", ik_i="Cinematica inversa + integral", pdg="PD + gravedad", dinv="Dinamica inversa + PID",
               smc="Robusto (modos deslizantes)", adapt="Adaptativo (Slotine-Li)")


def metricas(e, quieto):
    asent, c = np.zeros(len(quieto), bool), 0
    for i, x in enumerate(quieto):
        c = c + 1 if x else 0
        asent[i] = c > 40
    return e[asent], e[~quieto]


def verificar():
    """El simulador rapido contra datos reales: se le dan las ordenes grabadas en la validacion."""
    d = np.load(sorted((AQUI / "datos").glob("dyn_validacion_*.npz"))[-1])
    rad = lambda raw: np.radians((raw - 2048) * 360 / 4096 + np.array([0.0, 90.0, -90.0, 0.0, 0.0]))
    t = np.arange(2000) * DT
    q = np.array([np.interp(t, d["t_lectura"], rad(d["lectura"][:, :, 0])[:, j]) for j in range(5)]).T
    u = np.array([np.interp(t, d["t_orden"], rad(d["orden"])[:, j]) for j in range(5)]).T
    P = preparar(None, r=dict(q=q, quieto=np.zeros(2000, bool), play_raw=[0] * 5))
    P["uff"] = u
    pl = {k: v[None].copy() for k, v in M0.items()}; pl["carga"] = np.zeros((1, 1)); pl["J"] = np.maximum(pl["J"], J_PISO)
    e = simular(P, pl, "dinv", dict(kp=[0], kd=[0], ki=[0]), np.zeros(5))[50:-10]
    print(f"VERIFICACION del simulador contra el robot real: punta media {e.mean():.2f} mm, p95 {np.percentile(e, 95):.2f}, max {e.max():.2f}")
    assert np.isfinite(e).all() and e.mean() < 2.5, "el simulador rapido no reproduce al robot: no usar sus resultados"


def main():
    verificar()
    ref = {n: preparar(n) for n in ("juego", "rapido")}
    sigma = calibrar_ruido(ref["rapido"])
    print("ruido calibrado (Nm por junta):", np.round(sigma, 3).tolist())
    rng = np.random.default_rng(100)
    N_CAND, N_PL = 40, 4
    afinar = plantas(rng, N_PL, (0.0, 0.17))
    ganancias = {}
    print("\nAjuste de ganancias (mismo presupuesto: 40 combinaciones, 4 plantas)")
    for c, esp in ESPACIOS.items():
        cand = {k: rng.uniform(*lim, N_CAND) for k, lim in esp.items()}
        pl = {k: np.tile(v, (N_CAND, 1)) for k, v in afinar.items()}
        gan = {k: np.repeat(v, N_PL) for k, v in cand.items()}
        e = simular(ref["rapido"], pl, c, gan, sigma, semilla=11)
        lleg, mov = metricas(e, ref["rapido"]["quieto"])
        nota = (np.percentile(lleg.reshape(-1, N_CAND, N_PL).transpose(1, 0, 2).reshape(N_CAND, -1), 98, axis=1)
                + 0.5 * np.percentile(mov.reshape(-1, N_CAND, N_PL).transpose(1, 0, 2).reshape(N_CAND, -1), 98, axis=1))
        nota = np.where(np.isfinite(nota), nota, np.inf)
        k = int(np.argmin(nota))
        ganancias[c] = {x: float(v[k]) for x, v in cand.items()}
        print(f"  {NOMBRES[c]:32s} " + " ".join(f"{x}={v:.3g}" for x, v in ganancias[c].items()), flush=True)
    resultados = {}
    N_TEST = 16
    for escenario, carga in (("SIN carga", (0.0, 0.0)), ("CON carga desconocida de 106 a 173 g", (0.106, 0.173))):
        prueba = plantas(np.random.default_rng(900 if carga[1] else 901), N_TEST, carga)
        for nombre in ("juego", "rapido"):
            print(f"\n{escenario} | velocidad {nombre} | 16 plantas que no se usaron para ajustar (mm)")
            print(f"{'controlador':32s} {'AL LLEGAR media':>15s} {'max':>6s} | {'MOVIENDOSE media':>16s} {'p95':>6s} {'max':>6s}")
            for c in NOMBRES:
                gan = {x: np.full(N_TEST, v) for x, v in ganancias.get(c, {}).items()}
                lleg, mov = metricas(simular(ref[nombre], prueba, c, gan, sigma, semilla=55), ref[nombre]["quieto"])
                r = dict(llegada_media=float(lleg.mean()), llegada_max=float(lleg.max()), mov_media=float(mov.mean()), mov_p95=float(np.percentile(mov, 95)), mov_max=float(mov.max()))
                resultados[f"{escenario}|{nombre}|{c}"] = r
                print(f"{NOMBRES[c]:32s} {r['llegada_media']:15.2f} {r['llegada_max']:6.2f} | {r['mov_media']:16.2f} {r['mov_p95']:6.2f} {r['mov_max']:6.2f}", flush=True)
    for nombre, P in ref.items():
        np.savez(AQUI / f"ctrl_{nombre}.npz", q=P["q"], v=P["v"], uff=P["uff"], ug=P["ug"], s=P["s"], Jz=P["Jz"], quieto=P["quieto"], play_raw=P["play_raw"], a=M0["a"])
    (AQUI / "controladores_sim.json").write_text(json.dumps(dict(ganancias=ganancias, ruido=sigma.tolist(), resultados=resultados), indent=1))


if __name__ == "__main__":
    main()
