"""Leyes de control (la misma matematica que control_comparar.py), en NumPy puro para el robot. Entrada: encoder en rad. Salida: orden en rad."""
import numpy as np

DT, CUENTA = 0.01, 2 * np.pi / 4096
LIM = np.radians(4.0)                                   # tope de toda correccion en linea


class Control:
    def __init__(self, tipo, ref, ganancias):
        self.tipo, self.r, self.g = tipo, ref, ganancias.get(tipo, {})
        self.integral, self.vm, self.previo = np.zeros(5), np.zeros(5), None
        self.theta = np.zeros(11)                       # adaptativo: carga (kg), friccion (5), offset (5)
        self.asentada = np.zeros(5)

    def paso(self, k, qm):
        r, g = self.r, self.g
        self.previo = qm if self.previo is None else self.previo
        self.vm = 0.6 * self.vm + 0.4 * (qm - self.previo) / DT
        self.previo = qm
        e, de = r["q"][k] - qm, r["v"][k] - self.vm
        viva = np.abs(e) > 1.2 * CUENTA
        if self.tipo == "ik":
            return r["q"][k].copy()
        if self.tipo == "dinv":
            self.integral = np.clip(self.integral + g["ki"] * e * DT * viva, -LIM, LIM)
            return r["uff"][k] + np.clip(g["kp"] * e + g["kd"] * de + self.integral, -LIM, LIM)
        if self.tipo.startswith("suave"):               # dinamica inversa sin vibrar: ganancias por grupo y reposo sin cazar
            distal = np.array([0, 0, 0, 1, 1])
            kp, kd, ki = (np.where(distal, g[n + "2"], g[n]) for n in ("kp", "kd", "ki"))
            parada = np.abs(r["v"][k]).max() < 1e-3
            self.asentada = np.where(parada & (np.abs(e) <= 3.0 * CUENTA), self.asentada + 1, 0)
            dormida = self.asentada > 15                # 0,15 s dentro de 3 cuentas: no integra ni deriva
            self.integral = np.clip(self.integral + ki * e * DT * (viva & ~dormida), -LIM, LIM)
            return r["uff"][k] + np.clip(kp * e + np.where(dormida, 0.0, kd * de) + self.integral, -LIM, LIM)
        if self.tipo == "adapt":
            s = de + g["lam"] * e
            sa = np.where(viva | (np.abs(de) > 0.05), s, 0.0)
            Ym, fr, th = 9.81 * r["Jz"][k], r["s"][k], self.theta
            th[0] = np.clip(th[0] + DT * g["gm"] * (sa @ Ym), 0, 0.25)
            th[1:6] = np.clip(th[1:6] + DT * g["gf"] * fr * sa, -0.3, 0.3)
            th[6:11] = np.clip(th[6:11] + DT * g["go"] * sa, -0.3, 0.3)
            tau = th[0] * Ym + th[1:6] * fr + th[6:11] + g["kd"] * s
            return r["uff"][k] + np.clip(r["a"] * tau, -LIM, LIM)
        raise ValueError(self.tipo)
