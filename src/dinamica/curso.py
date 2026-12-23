"""Leyes de control del curso (temas 0, 2 y 3), completas, para el SO-101. La MISMA clase corre en simulacion y en el robot.

Convencion del tema 2:  e = q - qd,  qr' = qd' - Lambda e,  s = q' - qr' = e' + Lambda e
Modelo:  M'(q) q'' + C(q,q') q' + g(q) + B q' + F sigma + o = tau,   M' = M + diag(J)   (J: inercia de motor identificada)
El servo solo acepta posicion:  modo 'puro'    u = q_med + qd' Td + a tau        (servo como fuente de torque)
                                modo 'hibrido' u = qd(t+Td) + a tau              (el resorte del servo sigue ayudando)"""
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

AQUI = Path(__file__).resolve().parent
model = pin.buildModelFromMJCF(str(Path(__file__).resolve().parents[2] / "hardware/model/so101_robonine.xml"))
model.armature = np.zeros(model.nv)
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IQ = [model.joints[model.getJointId(n)].idx_q for n in ARM]
IV = [model.joints[model.getJointId(n)].idx_v for n in ARM]
COLS = np.concatenate([10 * (model.getJointId(n) - 1) + np.arange(10) for n in ARM])
JR = model.getJointId("wrist_roll")
TCP = np.array(json.loads((AQUI / "tcp_en_junta.json").read_text()))
MOD = json.loads((AQUI / "modelo_mejorado.json").read_text())["parametros"]
M0 = {k: np.array([MOD[a][k] for a in ARM]) for k in MOD[ARM[0]]}
J_PISO = np.array([-0.008, -0.008, -0.007, -0.001, 0.0018])
M0["J"] = np.maximum(M0["J"], J_PISO)
DT, CUENTA = 0.01, 2 * np.pi / 4096
LIM = np.radians(8.0)                       # la orden nunca se aleja mas de esto de la referencia
CONTROLADORES = ["pdg", "tc", "slotine", "smc_sgn", "smc_sat", "rid", "imp"]


class Rigido:
    """Terminos del cuerpo rigido con Pinocchio (indices de las 5 juntas del brazo)."""
    def __init__(self):
        self.d = model.createData()
        self.Q, self.V, self.A = pin.neutral(model), np.zeros(model.nv), np.zeros(model.nv)
        self.pi = np.concatenate([model.inertias[i].toDynamicParameters() for i in range(1, model.njoints)])

    def poner(self, q, v=None, a=None):
        self.Q[IQ] = q
        self.V[IV] = 0 if v is None else v
        self.A[IV] = 0 if a is None else a

    def M(self, q):
        self.poner(q)
        M = pin.crba(model, self.d, self.Q)
        return (np.triu(M) + np.triu(M, 1).T)[np.ix_(IV, IV)]

    def g(self, q):
        self.poner(q)
        return pin.computeGeneralizedGravity(model, self.d, self.Q)[IV].copy()

    def nle(self, q, v):
        self.poner(q, v)
        return pin.nonLinearEffects(model, self.d, self.Q, self.V)[IV].copy()

    def Y(self, q, v, a):
        self.poner(q, v, a)
        return pin.computeJointTorqueRegressor(model, self.d, self.Q, self.V, self.A)[IV].copy()

    def Y_slotine(self, q, v, vr, ar):
        """Y tal que Y pi = M(q) ar + C(q,v) vr + g(q), con C de Christoffel (por polarizacion: exacto)."""
        base = self.Y(q, 0, 0)
        yc = lambda w: self.Y(q, w, 0) - base
        return self.Y(q, 0, ar) + 0.5 * (yc(v + vr) - yc(v) - yc(vr))

    def punta(self, q, v):
        """x, x', J (3x5), J' q' del TCP."""
        self.poner(q, v)
        pin.forwardKinematics(model, self.d, self.Q, self.V, np.zeros(model.nv))
        pin.computeJointJacobians(model, self.d, self.Q)
        oMi = self.d.oMi[JR]
        r = oMi.rotation @ TCP
        Jf = pin.getJointJacobian(model, self.d, JR, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, IV]
        J = Jf[:3] - np.cross(r, Jf[3:].T).T
        vel = pin.getVelocity(model, self.d, JR, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        acc = pin.getClassicalAcceleration(model, self.d, JR, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        w = vel.angular
        Jdv = acc.linear + np.cross(acc.angular, r) + np.cross(w, np.cross(w, r))
        return oMi.translation + r, J @ v, J, Jdv


def lyapunov(H, P):
    """Resuelve H^T Q + Q H = -P."""
    n = len(H)
    A = np.kron(np.eye(n), H.T) + np.kron(H.T, np.eye(n))
    return np.linalg.solve(A, -P.reshape(-1, order="F")).reshape(n, n, order="F")


def preparar(q):
    """Senales de la referencia (muestras, 5): velocidad, aceleracion, sentido de friccion, punta deseada."""
    v = np.gradient(q, DT, axis=0); a = np.gradient(v, DT, axis=0)
    s = np.zeros_like(q)
    for k in range(1, len(q)):
        s[k] = np.clip(s[k - 1] + (q[k] - q[k - 1]) / np.radians(0.25), -1, 1)
    R = Rigido()
    x = np.array([R.punta(q[k], v[k])[0] for k in range(len(q))])
    xv = np.gradient(x, DT, axis=0); xa = np.gradient(xv, DT, axis=0)
    # inercia tipica de cada junta: escala las ganancias para que valgan lo mismo en juntas pesadas y ligeras
    m_tip = np.mean([np.diag(R.M(qk)) for qk in q[::50]], axis=0) + M0["J"]
    return dict(q=q, v=v, a=a, s=s, x=x, xv=xv, xa=xa, m_tip=np.maximum(m_tip, 0.004))


class Control:
    def __init__(self, tipo, modo, ref, g):
        self.tipo, self.modo, self.r, self.g = tipo, modo, ref, g
        self.R = Rigido()
        self.vm, self.previo, self.integral = np.zeros(5), None, np.zeros(5)
        # vector COMPLETO de parametros: 50 de eslabones + J, B, F, o por junta
        self.pi0 = np.concatenate([self.R.pi[COLS], M0["J"], M0["B"], M0["F"] + M0["G"] * 0.5, M0["o"]])
        masas = np.array([model.inertias[model.getJointId(n)].mass for n in ARM])
        sig = []
        for i, m in enumerate(masas):
            I = np.abs(self.R.pi[COLS[10 * i + np.array([4, 6, 9])]]).mean()
            sig += [0.6 * m] + [0.03 * m] * 3 + [0.5 * I + 2e-5] * 6
        self.sig = np.array(sig + [0.01] * 5 + [0.4] * 5 + [0.25] * 5 + [0.15] * 5)
        self.pi = self.pi0.copy()
        if tipo == "rid":
            kp, kd = g["kp"], 2 * g["zeta"] * np.sqrt(g["kp"])
            H = np.block([[np.zeros((5, 5)), np.eye(5)], [-kp * np.eye(5), -kd * np.eye(5)]])
            self.DtQ = np.vstack([np.zeros((5, 5)), np.eye(5)]).T @ lyapunov(H, np.eye(10))

    def paso(self, k, qm):
        r, g, R = self.r, self.g, self.R
        self.previo = qm if self.previo is None else self.previo
        self.vm = 0.6 * self.vm + 0.4 * (qm - self.previo) / DT
        self.previo = qm
        q, v = qm, self.vm
        qd, vd, ad, sig_f = r["q"][k], r["v"][k], r["a"][k], r["s"][k]
        J_m, mt = M0["J"], r["m_tip"]
        t = self.tipo
        grav = R.g(q)
        roce = (M0["F"] + M0["G"] * np.abs(grav)) * sig_f
        modelo_n = lambda vel: R.nle(q, v) + M0["B"] * vel + roce + M0["o"]
        if t == "pdg":                                              # tema 0: PD + gravedad
            tau = grav + g["kp"] * mt * (qd - q) - g["kd"] * mt * v
        elif t == "tc":                                             # tema 0: torque calculado (PID)
            self.integral = np.clip(self.integral + (qd - q) * DT * (np.abs(qd - q) > 1.2 * CUENTA), -0.05, 0.05)
            y = ad + 2 * g["zeta"] * np.sqrt(g["kp"]) * (vd - v) + g["kp"] * (qd - q) + g["ki"] * self.integral
            tau = (R.M(q) + np.diag(J_m)) @ y + modelo_n(v)
        elif t in ("slotine", "smc_sgn", "smc_sat"):
            e, de = q - qd, v - vd
            vr, ar = vd - g["lam"] * e, ad - g["lam"] * de
            s = v - vr
            if t == "slotine":                                      # tema 2, diap. 23: u = Y pi^ - Kd s ; pi^' = -P Y^T s
                Y = np.hstack([R.Y_slotine(q, v, vr, ar)[:, COLS], np.diag(ar), np.diag(vr), np.diag(sig_f), np.eye(5)])
                activo = np.abs(qd - q) > 1.2 * CUENTA
                self.pi = self.pi - DT * g["gamma"] * self.sig ** 2 * (Y.T @ np.where(activo | (np.abs(de) > 0.05), s, 0.0))
                self.pi = np.clip(self.pi, self.pi0 - 3 * self.sig, self.pi0 + 3 * self.sig)      # proyeccion: evita la deriva
                pinza = grav - R.Y(q, 0, 0)[:, COLS] @ R.pi[COLS]       # peso de dedos y pinon (no estan en las 5 juntas)
                tau = Y @ self.pi + pinza - g["kd"] * mt * s
            else:                                                   # tema 2, diap. 27: u = tau_eq^ - Kd s - rho sgn(s)
                Mq = R.M(q)
                teq = R.Y_slotine(q, v, vr, ar)[:, COLS] @ R.pi[COLS] + J_m * ar + M0["B"] * vr + roce + M0["o"]
                teq += R.g(q) - R.Y(q, 0, 0)[:, COLS] @ R.pi[COLS]  # eslabones que no se mueven (pinza)
                conm = np.sign(s) if t == "smc_sgn" else np.clip(s / g["phi"], -1, 1)
                tau = teq - g["kd"] * mt * s - g["rho"] * conm
        elif t == "rid":                                            # tema 2, diap. 28-29: dinamica inversa robusta
            xi = np.concatenate([qd - q, vd - v])
            z = self.DtQ @ xi
            nz = np.linalg.norm(z)
            y = ad + 2 * g["zeta"] * np.sqrt(g["kp"]) * (vd - v) + g["kp"] * (qd - q) + g["rho"] * z / max(nz, g["phi"])
            tau = (R.M(q) + np.diag(J_m)) @ y + modelo_n(v)
        elif t == "imp":                                            # tema 3: impedancia, caso Md = Mx (sin sensor de fuerza)
            x, xv, Jx, Jdv = R.punta(q, v)
            F = g["kx"] * (r["x"][k] - x) + 2 * g["zeta"] * np.sqrt(g["kx"] * 0.15) * (r["xv"][k] - xv)
            Jp = Jx.T @ np.linalg.inv(Jx @ Jx.T + 1e-4 * np.eye(3))
            nulo = np.eye(5) - Jp @ Jx
            postura = mt * (g["kn"] * (qd - q) - 2 * np.sqrt(g["kn"]) * (v - vd))
            tau = Jx.T @ F + (R.M(q) + np.diag(J_m)) @ (Jp @ (r["xa"][k] - Jdv)) + modelo_n(v) + nulo.T @ postura
        else:
            raise ValueError(t)
        adel = np.minimum(k + int(round(M0["Td"].mean() / DT)), len(r["q"]) - 1)
        base = q + vd * M0["Td"] if self.modo == "puro" else r["q"][adel]
        return np.clip(base + M0["a"] * tau, qd - LIM, qd + LIM)
