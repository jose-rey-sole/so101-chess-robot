"""Cinematica directa / Jacobiano / cinematica inversa numerica del SO-101 + gripper Robonine.

Usa el MISMO MJCF que la simulacion (generado desde Fusion), asi FK = geometria real del CAD,
incluido el offset lateral de ~7 mm del eje del gripper respecto al plano del brazo.

Marco mundo = marco de Fusion:  X derecha, Y hacia el tablero, Z arriba, origen en el eje de la base.
Marco TCP (site 'tcp'):  z = direccion de aproximacion (hacia donde apuntan los dedos),
                         x = eje de cierre de los dedos (-X mundo en la pose cero), y = z x x.
"""
from __future__ import annotations
import numpy as np
import math
import mujoco
import yaml
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_config(path=None):
    return yaml.safe_load(open(path or HERE.parents[1] / "configs" / "config.yaml"))


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def rot_align(z_dir, x_hint=None):
    """Matriz de rotacion con eje z = z_dir y x lo mas cercano posible a x_hint (opcional)."""
    z = np.asarray(z_dir, float)
    z = z / np.linalg.norm(z)
    if x_hint is None:
        x_hint = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.asarray(x_hint, float)
    x = x - z * (x @ z)
    n = np.linalg.norm(x)
    x = x / n if n > 1e-9 else np.cross(z, [0, 1.0, 0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _cross(a, b):
    """producto vectorial de dos vectores de 3 (mismo resultado que np.cross, mucho mas rapido: el IK lo llama cientos de miles de veces)."""
    a0, a1, a2 = a.tolist(); b0, b1, b2 = b.tolist()
    return np.array((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0))


_I3, _I5 = np.eye(3), np.eye(5)


class SO101Kin:
    def __init__(self, xml_path=None, cfg=None):
        self.cfg = cfg or load_config()
        xml_path = xml_path or (HERE / self.cfg["model"]["robot_xml"])
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.arm = self.cfg["arm_joints"]
        self.jid = [m.joint(n).id for n in self.arm]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.lo = np.array([m.jnt_range[j, 0] for j in self.jid])
        self.hi = np.array([m.jnt_range[j, 1] for j in self.jid])
        self.site = m.site("tcp").id
        self.q_ref = np.array([0.0, 1.5708, -1.5708, 0.0, 0.0])      # postura "ready" (sesgo del IK)
        # el gripper (piñon + dedos) se deja abierto en el modelo cinematico
        g = m.joint(self.cfg["gripper_joint"])
        self.data.qpos[m.jnt_qposadr[g.id]] = m.jnt_range[g.id, 1]
        for n in ("jaw_1_slide", "jaw_2_slide"):
            jj = m.joint(n)
            self.data.qpos[m.jnt_qposadr[jj.id]] = m.jnt_range[jj.id, 1]

    # ------------------------------------------------------------------ FK / Jacobiano
    def _set(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q):
        """-> (p[3] en m, R[3x3]) del TCP en el mundo."""
        self._set(np.asarray(q, float))
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def jac(self, q):
        """-> Jp[3x5], Jr[3x5] (velocidad lineal/angular del TCP respecto a qdot de las 5 juntas)."""
        self._set(np.asarray(q, float))
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self.site)
        return jp[:, self.dadr], jr[:, self.dadr]

    # ------------------------------------------------------------------ IK numerica (DLS ponderada)
    def ik(self, p_des, z_des=(0, 0, -1), x_des=None, q0=None, max_iters=None, margin=0.0, **kw):
        """Resuelve q (5 juntas) para: posicion TCP = p_des, eje de aproximacion = z_des
        y (opcional) eje de cierre de los dedos alineado con x_des (resuelto con wrist_roll).

        El brazo tiene 5 GDL: 3 (posicion) + 2 (direccion de aproximacion) = 5 -> no se puede fijar
        tambien el giro sobre el eje de aproximacion salvo con wrist_roll, que es el 5to GDL (peso w_roll).
        Devuelve (q, info) con info = dict(ok, pos_err_m, ang_err_rad, iters).
        """
        c = {**self.cfg["control"]["ik"], **kw}
        q = np.array(self.q_ref if q0 is None else q0, float).copy()
        z_d = np.asarray(z_des, float) / np.linalg.norm(z_des)
        n_it = max_iters or c["max_iters"]
        lam, wp, wa, wr, wq = c["damping"], c["w_pos"], c["w_approach"], c["w_roll"], c["posture_weight"]
        xd = None
        if x_des is not None:
            xd = np.asarray(x_des, float)
            xd = xd - z_d * (xd @ z_d)
            xd /= np.linalg.norm(xd)
        p_des = np.asarray(p_des, float); ridge = (lam ** 2 + wq) * _I5; lo, hi = self.lo + margin, self.hi - margin
        data, model, site, dadr = self.data, self.model, self.site, self.dadr
        jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv)); J = np.empty((7 if xd is not None else 6, 5)); e = np.empty(len(J))
        for it in range(n_it):
            self._set(q)                                  # una sola actualizacion cinematica para posicion y jacobiano
            p, R = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
            mujoco.mj_jacSite(model, data, jp, jr, site); Jp, Jr = jp[:, dadr], jr[:, dadr]
            zt, xt = R[:, 2], R[:, 0]
            e_p = p_des - p
            e_a = _cross(zt, z_d)                         # gira zt hacia z_d
            P = _I3 - zt[:, None] * zt                    # el giro sobre zt es libre para la aproximacion
            J[0:3] = wp * Jp; J[3:6] = wa * (P @ Jr); e[0:3] = wp * e_p; pa = P @ e_a; e[3:6] = wa * pa
            e_r = 0.0
            if xd is not None:
                xt_p = xt - zt * (xt @ zt)
                e_r = math.atan2(_cross(xt_p, xd) @ zt, xt_p @ xd)
                # el gripper es simetrico: alinear con +xd o -xd, lo que quede mas cerca (evita limites de roll)
                if e_r > math.pi / 2:
                    e_r -= math.pi
                elif e_r < -math.pi / 2:
                    e_r += math.pi
                J[6] = wr * (zt @ Jr); e[6] = wr * e_r
            H = J.T @ J + ridge
            dq = np.linalg.solve(H, J.T @ e)
            q = np.minimum(np.maximum(q + dq, lo), hi)
            pe, ae = math.sqrt(e_p @ e_p), math.sqrt(pa @ pa)
            if pe < c["tol_pos_m"] and ae < c["tol_ang_rad"] and (xd is None or abs(e_r) < 0.03):
                return q, dict(ok=True, pos_err_m=pe, ang_err_rad=ae, iters=it + 1)
        return q, dict(ok=False, pos_err_m=pe, ang_err_rad=ae, iters=n_it)

    def ik_multi(self, p_des, z_des=(0, 0, -1), x_des=None, q0=None, tries=8, seed=0, first_success=False, **kw):
        """IK con varios arranques (la actual, 'ready' y aleatorios). Devuelve la mejor solucion
        (la mas cercana a q0 entre las que convergen)."""
        rng = np.random.default_rng(seed)
        starts = [q0] if q0 is not None else []
        starts += [self.q_ref]
        starts += [rng.uniform(self.lo, self.hi) for _ in range(tries)]
        best = None
        qc = np.array(q0 if q0 is not None else self.q_ref)
        for s in starts:
            q, info = self.ik(p_des, z_des, x_des, q0=np.clip(s, self.lo + kw.get('margin', 0.0), self.hi - kw.get('margin', 0.0)), **kw)
            if info["ok"]:
                if first_success:
                    return q, info  # Solo para consultas de factibilidad, no seleccion de postura.
                cost = np.linalg.norm(q - qc)
                if best is None or cost < best[0]:
                    best = (cost, q, info)
        if best is None:
            return q, info
        return best[1], best[2]

    def ik_auto_tilt(self, p_des, x_des=None, q0=None, tilts_deg=(0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80), **kw):
        """Prueba aproximaciones cada vez mas inclinadas (desde vertical hacia afuera) hasta que el IK converge.
        Los cuadros lejanos del tablero NO son alcanzables con la pinza vertical (ver docs). Devuelve
        (q, info, tilt_deg, z_des)."""
        u = np.array([p_des[0], p_des[1]], float)
        u = u / (np.linalg.norm(u) + 1e-9)
        last = None
        for t in np.radians(tilts_deg):
            z_des = np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)])
            q, info = self.ik_multi(p_des, z_des, x_des, q0=q0, tries=4, **kw)
            last = (q, info, float(np.degrees(t)), z_des)
            if info["ok"]:
                return last
        return last

    # ------------------------------------------------------------------ utilidades
    def reach_report(self, z=0.0, approach=(0, 0, -1), n=40):
        """Mapa rapido de alcanzabilidad a una altura z (para validar contra tus parametros reach90_*)."""
        out = []
        for y in np.linspace(0.04, 0.34, n):
            q, info = self.ik_multi(np.array([-0.00706, y, z]), approach, tries=4)
            out.append((y, info["ok"]))
        return out
