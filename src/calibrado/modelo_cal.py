"""Cinematica CALIBRADA del SO-101 (lee calibracion_ultima.json). q = encoders convertidos al modelo (rad), como siempre.
Unidades: mm, en el marco base del modelo calibrado."""
import json

import numpy as np

import calibrar as Z
import comun as C

DATOS = json.loads((C.AQUI / "calibracion_ultima.json").read_text())
ELEGIDO = "geometria + flexion"
_site = C.kin.model.site("tcp")
_Rs = np.zeros(9)
Z.mujoco.mju_quat2Mat(_Rs, _site.quat)
T_GT = C.T(_Rs.reshape(3, 3), _site.pos * 1000)
_med = C.AQUI / "tcp_medido.json"
if _med.exists():                       # punta medida con la silueta de los dedos (el CAD la daba 5,8 mm mas larga)
    T_GT[:3, 3] = json.loads(_med.read_text())["tcp_en_gripper_mm"]


class Cal:
    def __init__(self, nombre=ELEGIDO):
        m = DATOS["modelos"][nombre]
        self.e = m["extra"]
        self.Tgc = np.array(m["T_gripper_camara"])
        self.Tbs = np.array(m["T_base_hoja"])

    def gripper(self, q):
        return Z.gripper(np.asarray(q, float), self.e)

    def tcp(self, q):
        """-> 4x4 del centro entre las yemas (z = direccion de los dedos, x = eje de cierre)."""
        return self.gripper(q) @ T_GT

    def ik(self, p, z_des, x_des, q0, vueltas=60):
        """Gauss-Newton sobre el modelo calibrado, mismos pesos que la IK del juego. -> (q, error mm, error de eje deg)"""
        z_des, x_des = z_des / np.linalg.norm(z_des), x_des / np.linalg.norm(x_des)

        def res(q):
            T = self.tcp(q)
            R = T[:3, :3]
            xo = x_des - R[:, 2] * (x_des @ R[:, 2]); xo /= np.linalg.norm(xo)
            # la posicion manda (1 mm pesa como ~4 deg de eje); la orientacion solo desempata
            return np.r_[(T[:3, 3] - p) / 33, 0.4 * (R[:, 2] - z_des), 0.05 * (R[:, 0] - xo)]

        q = np.array(q0, float)
        if abs(q[4]) > np.pi / 2:
            q[4] -= np.sign(q[4]) * np.pi
        for _ in range(vueltas):
            r = res(q)
            J = np.array([(res(q + dq) - r) / 1e-5 for dq in np.eye(5) * 1e-5]).T
            paso = np.linalg.solve(J.T @ J + 1e-6 * np.eye(5), -J.T @ r)
            q = np.clip(q + paso, C.kin.lo + 0.02, C.kin.hi - 0.02)
            if np.abs(paso).max() < 1e-6:
                break
        if self.respaldo and np.linalg.norm(self.tcp(q)[:3, 3] - p) > 0.5:
            # SOLO cuando se pide (columnas que el metodo normal no logra construir): usado siempre, aceptaba en d7 una
            # columna con la muneca en el tope y un quiebro brusco que antes se descartaba (corte del 8-dic 14:53)
            # con el brazo casi estirado (fila 1) el paso de arriba salta y se queda pegado a los topes aunque el punto SI se
            # alcanza (8-dic: c1 y f1). Segundo intento amortiguado: pasos cortos y solo si mejora. No cambia lo que ya salia.
            q2 = self._amortiguado(res, q0)
            if np.linalg.norm(self.tcp(q2)[:3, 3] - p) < np.linalg.norm(self.tcp(q)[:3, 3] - p):
                q = q2
        T = self.tcp(q)
        return q, float(np.linalg.norm(T[:3, 3] - p)), float(np.degrees(np.arccos(np.clip(T[:3, 2] @ z_des, -1, 1))))

    respaldo = False

    def ik_cercana(self, p, z_des, x_des, q0):
        """Solo el metodo amortiguado: la solucion MAS CERCANA a q0 (para recorrer caminos sin saltos). -> (q, error mm)"""
        z_des, x_des = z_des / np.linalg.norm(z_des), x_des / np.linalg.norm(x_des)

        def res(q):
            T = self.tcp(q)
            R = T[:3, :3]
            xo = x_des - R[:, 2] * (x_des @ R[:, 2]); xo /= np.linalg.norm(xo)
            return np.r_[(T[:3, 3] - p) / 33, 0.4 * (R[:, 2] - z_des), 0.05 * (R[:, 0] - xo)]

        q = self._amortiguado(res, q0)
        return q, float(np.linalg.norm(self.tcp(q)[:3, 3] - p))

    @staticmethod
    def _amortiguado(res, q0, vueltas=150):
        """Levenberg-Marquardt con paso limitado."""
        q = np.clip(np.array(q0, float), C.kin.lo + 0.02, C.kin.hi - 0.02)
        r, mu = res(q), 1e-3
        for _ in range(vueltas):
            J = np.array([(res(q + dq) - r) / 1e-5 for dq in np.eye(5) * 1e-5]).T
            paso = np.linalg.solve(J.T @ J + mu * np.eye(5), -J.T @ r)
            paso *= min(1.0, 0.12 / max(np.abs(paso).max(), 1e-12))
            nuevo = np.clip(q + paso, C.kin.lo + 0.02, C.kin.hi - 0.02)
            rn = res(nuevo)
            if np.linalg.norm(rn) < np.linalg.norm(r):
                q, r, mu = nuevo, rn, max(mu * 0.4, 1e-7)
                if np.abs(paso).max() < 1e-6:
                    break
            else:
                mu *= 5
                if mu > 1e4:
                    break
        return q

    def resolver_en(self, Tplano, x, y, alto, inclinaciones=(0, 5, 10, 15, 20, 25, 30, 40, 50), q0=None):
        """Punto (x, y, alto) de un plano (hoja o tablero) con la herramienta lo mas vertical posible. -> (q, error mm, inclinacion)"""
        n = Tplano[:3, 2]
        p = (Tplano @ np.array([x, y, alto, 1.0]))[:3]
        fuera = np.array([p[0], p[1], 0.0]); fuera -= n * (fuera @ n); fuera /= np.linalg.norm(fuera)
        mejor = None
        for t in np.radians(inclinaciones):
            z_des = -n * np.cos(t) + fuera * np.sin(t)
            qn, _ = C.kin.ik_multi(p / 1000, z_des, np.array([-1.0, 0, 0]), q0=q0, tries=4)
            q, err, ang = self.ik(p, z_des, np.array([-1.0, 0, 0]), qn)
            if mejor is None or err + 0.1 * ang < mejor[3]:
                mejor = (q, err, float(np.degrees(t)), err + 0.1 * ang)
            if err < 0.3 and ang < 5.0:
                return q, err, float(np.degrees(t))
        return mejor[:3]
