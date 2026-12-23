#!/usr/bin/env python3
"""Controlador por DINAMICA INVERSA + realimentacion, y su prueba de robustez en simulacion. NO toca el robot.
  /usr/bin/python3 src/dinamica/control_sim.py

  u(t) = q_d(t+Td) + a * [ (M+J) qdd_d + C qd_d + g + B qd_d + (F + G|g|) s + o ]  (t+Td)     <- anticipa (se calcula antes)
         + kp (q_d - q) + ki ∫(q_d - q)                                                      <- corrige con encoders (en linea)
  s = sentido de la ultima marcha (la friccion no desaparece al detenerse).

La planta simulada NO es la del controlador: friccion con histeresis, parametros perturbados, retardo distinto, carga desconocida y encoder cuantizado."""
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

AQUI = Path(__file__).resolve().parent
model = pin.buildModelFromMJCF(str(Path(__file__).resolve().parents[2] / "hardware/model/so101_robonine.xml"))
model.armature = np.zeros(model.nv)
data = model.createData()
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IQ = [model.joints[model.getJointId(n)].idx_q for n in ARM]
IV = [model.joints[model.getJointId(n)].idx_v for n in ARM]
JR = model.getJointId("wrist_roll")
TCP = np.array(json.loads((AQUI / "tcp_en_junta.json").read_text()))
MOD = json.loads((AQUI / "modelo_dinamico.json").read_text())["juntas"]
M = {k: np.array([MOD[n][k] for n in ARM]) for k in ("a", "Td", "J", "B", "F", "G", "o")}
DT, SUB, CUENTA = 0.01, 5, 2 * np.pi / 4096
h = DT / SUB
DELTA_ROCE = np.radians(0.25)                    # recorrido para que la friccion cambie de sentido
LIM_CORR = np.radians(4.0)                       # tope de la correccion en linea (seguridad)


def sentido(qd):
    """Sentido de la friccion siguiendo la referencia, con memoria al detenerse."""
    s = np.zeros_like(qd)
    for k in range(1, len(qd)):
        d = qd[k] - qd[k - 1]
        s[k] = np.clip(s[k - 1] + d / DELTA_ROCE, -1, 1)
    return s


def anticipacion(qd, modelo=M, peso=True):
    """Orden anticipada (rad) para seguir qd (muestras, 5)."""
    v = np.gradient(qd, DT, axis=0); a = np.gradient(v, DT, axis=0)
    s = sentido(qd)
    Q, V, A = pin.neutral(model), np.zeros(model.nv), np.zeros(model.nv)
    extra = np.empty_like(qd)
    for k in range(len(qd)):
        Q[IQ], V[IV], A[IV] = qd[k], v[k], a[k]
        rb = pin.rnea(model, data, Q, V, A)[IV]
        g = pin.computeGeneralizedGravity(model, data, Q)[IV]
        extra[k] = modelo["a"] * (rb + modelo["J"] * a[k] + modelo["B"] * v[k] + (modelo["F"] + modelo["G"] * np.abs(g)) * s[k] + modelo["o"])
    t = np.arange(len(qd)) * DT
    return np.array([np.interp(t + modelo["Td"][j], t, qd[:, j] + extra[:, j]) for j in range(5)]).T


def punta(q):
    Q, out = pin.neutral(model), np.empty((len(q), 3))
    for k, x in enumerate(q):
        Q[IQ] = x
        pin.forwardKinematics(model, data, Q)
        out[k] = data.oMi[JR].act(TCP)
    return out * 1000


def planta_perturbada(rng):
    p = {k: v.copy() for k, v in M.items()}
    for k, amp in (("a", 0.15), ("J", 0.5), ("B", 0.3), ("F", 0.4), ("G", 0.4)):
        p[k] = p[k] * rng.uniform(1 - amp, 1 + amp, 5)
    p["Td"] = np.clip(p["Td"] + rng.uniform(-0.02, 0.02, 5), 0, 0.12)
    p["o"] = p["o"] + rng.uniform(-0.05, 0.05, 5)
    p["carga_kg"] = float(rng.uniform(0.0, 0.17))
    return p


def simular(qd, uff, p, kp, ki):
    """Lazo cerrado a 100 Hz sobre la planta p. -> q real simulada."""
    n = len(qd)
    carga = p.get("carga_kg", 0.0)
    cola = np.repeat(uff[:1], 20, axis=0)                          # ordenes ya enviadas (para el retardo)
    q = uff[0] - 0.0
    q = qd[0].copy(); v = np.zeros(5); z = np.zeros(5); integral = np.zeros(5)
    cola = np.repeat(uff[:1], 20, axis=0)
    retardo = p["Td"] / DT
    Q, V = pin.neutral(model), np.zeros(model.nv)
    out = np.empty((n, 5))
    for k in range(n):
        leido = np.round(q / CUENTA) * CUENTA
        e = qd[k] - leido
        activo = np.abs(e) > 1.2 * CUENTA                          # banda muerta: evita que la integral haga vibrar
        integral = np.clip(integral + ki * e * DT * activo, -LIM_CORR, LIM_CORR)
        u = uff[k] + np.clip(kp * e + integral, -LIM_CORR, LIM_CORR)
        u = np.round(u / CUENTA) * CUENTA
        cola = np.vstack([cola[1:], u])
        i0 = np.clip(len(cola) - 1 - retardo, 0, len(cola) - 1)
        lo = np.floor(i0).astype(int); w = i0 - lo
        ud = np.array([(1 - w[j]) * cola[lo[j], j] + w[j] * cola[min(lo[j] + 1, len(cola) - 1), j] for j in range(5)])
        Q[IQ] = q
        Mm = pin.crba(model, data, Q); Mm = (np.triu(Mm) + np.triu(Mm, 1).T)[np.ix_(IV, IV)]
        V[IV] = v
        nle = pin.nonLinearEffects(model, data, Q, V)[IV].copy()
        g = pin.computeGeneralizedGravity(model, data, Q)[IV].copy()
        if carga:                                                   # peso desconocido en el TCP
            pin.computeJointJacobians(model, data, Q); pin.updateFramePlacements(model, data)
            R, pj = data.oMi[JR].rotation, data.oMi[JR].translation
            Jw = pin.getJointJacobian(model, data, JR, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            r = R @ TCP
            Jz = Jw[2] + np.cross(Jw[3:].T, r)[:, 2]
            nle += carga * 9.81 * Jz[IV]; g += carga * 9.81 * Jz[IV]
        H = Mm + np.diag(p["J"])
        Fr = p["F"] + p["G"] * np.abs(g)
        for _ in range(SUB):
            dq = h * v
            z = np.clip(z + dq / DELTA_ROCE, -1, 1)                  # friccion con histeresis (Dahl)
            tau = (ud - q) / p["a"] - nle - Fr * z - p["o"]
            amort = p["B"] + np.where(np.abs(z) < 0.999, h * Fr / DELTA_ROCE, 0.0)
            v = np.linalg.solve(H + h * np.diag(amort), H @ v + h * tau)
            q = q + h * v
        out[k] = q
    return out


def evaluar(qd, quieto, uff, plantas, kp, ki):
    mov, rep = [], []
    ref = punta(qd[::3])
    q_s = quieto[::3]
    # en las pausas se mide tras 0,4 s de asentamiento
    asent = np.zeros_like(quieto)
    k = 0
    for i, x in enumerate(quieto):
        k = k + 1 if x else 0
        asent[i] = k > 40
    for p in plantas:
        q = simular(qd, uff, p, kp, ki)
        d = np.linalg.norm(punta(q[::3]) - ref, axis=1)
        mov.append(d[~q_s]); rep.append(d[asent[::3]])
    return np.concatenate(mov), np.concatenate(rep), np.array([r.max() for r in rep])


def main():
    rng = np.random.default_rng(7)
    plantas = [planta_perturbada(rng) for _ in range(12)]
    ref = dict(np.load(AQUI / "ref_juego.npz"))
    uff = anticipacion(ref["q"])
    print("Busqueda de ganancias de la correccion (6 plantas perturbadas, recorrido a velocidad de juego)")
    mejor = None
    for kp in (0.0, 0.4, 0.8):
        for ki in (0.0, 1.5, 4.0):
            mov, rep, _ = evaluar(ref["q"], ref["quieto"], uff, plantas[:6], kp, ki)
            nota = np.percentile(rep, 98) + 0.5 * np.percentile(mov, 98)
            print(f"  kp {kp:.1f} ki {ki:.1f}: al llegar p98 {np.percentile(rep, 98):5.2f} mm | en movimiento p98 {np.percentile(mov, 98):5.2f} mm", flush=True)
            if mejor is None or nota < mejor[0]:
                mejor = (nota, kp, ki)
    _, kp, ki = mejor
    print(f"\nElegido kp {kp} ki {ki}. Prueba con 12 plantas perturbadas (parametros mal + carga desconocida de 0 a 170 g)")
    resumen = {}
    for nombre in ("juego", "rapido"):
        ref = dict(np.load(AQUI / f"ref_{nombre}.npz"))
        uff = anticipacion(ref["q"])
        print(f"\n[{nombre}]  {'controlador':38s} {'AL LLEGAR medio':>15s} {'max':>6s} {'| MOVIENDOSE medio':>18s} {'p95':>6s} {'max':>6s}")
        for etiqueta, u, kp_, ki_ in (("solo cinematica inversa", ref["q"], 0.0, 0.0), ("cinematica + correccion", ref["q"], kp, ki),
                                      ("dinamica inversa", uff, 0.0, 0.0), ("dinamica inversa + correccion", uff, kp, ki)):
            mov, rep, peor = evaluar(ref["q"], ref["quieto"], u, plantas, kp_, ki_)
            resumen[f"{nombre}/{etiqueta}"] = dict(llegada_media=float(rep.mean()), llegada_max=float(rep.max()), mov_media=float(mov.mean()), mov_max=float(mov.max()))
            print(f"         {etiqueta:38s} {rep.mean():15.2f} {rep.max():6.2f} | {mov.mean():15.2f} {np.percentile(mov, 95):6.2f} {mov.max():6.2f}", flush=True)
        np.savez(AQUI / f"ctrl_{nombre}.npz", q=ref["q"], quieto=ref["quieto"], uff=uff, play_raw=ref["play_raw"], kp=kp, ki=ki)
    (AQUI / "robustez_sim.json").write_text(json.dumps(dict(kp=kp, ki=ki, resultados=resumen), indent=1))


if __name__ == "__main__":
    main()
