"""Lazo cerrado cartesiano (resolved-rate con realimentacion) + trayectorias minimum-jerk.

Arquitectura de capas (igual en simulacion y en el robot real):

  planificador de tareas  ->  trayectoria cartesiana (p_ref, v_ref, z_ref, x_ref)
        |                                  |
        |            ClosedLoopController.step()   <-- q_meas (encoders)  y, opcional, pose EE externa (vision)
        |                                  |
        |                     q_cmd (posiciones objetivo)  -> servos STS3215 (lazo de posicion interno del servo)

El STS3215 solo acepta POSICION objetivo y cierra su propio lazo interno; por eso el lazo "cerrado" que
implementamos es el externo: lee posicion real, calcula el error de la punta (TCP) y corrige q_cmd.
"""
from __future__ import annotations
import numpy as np
from so101_kin import SO101Kin


def min_jerk(tau):
    """s(tau), ds/dtau para tau in [0,1] (perfil de 5to orden: v=a=0 en los extremos)."""
    tau = np.clip(tau, 0.0, 1.0)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    return s, ds


def _xdes(x, s):
    """eje de cierre deseado: un vector fijo, o un par (x0, x1) interpolado con el avance s del tramo (cierre tangencial: gira con el pan)."""
    if isinstance(x, tuple):
        v = (1 - s) * np.asarray(x[0], float) + s * np.asarray(x[1], float); return v / np.linalg.norm(v)
    return x


class Segment:
    """Tramo recto en el espacio cartesiano de duracion T. z/x: orientacion deseada al final del tramo."""

    def __init__(self, p0, p1, z0, z1, x_des, T, gripper=None, label=""):
        self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        self.z0, self.z1 = np.asarray(z0, float), np.asarray(z1, float)
        self.x_des, self.T, self.gripper, self.label = x_des, max(T, 1e-3), gripper, label

    def sample(self, t):
        s, ds = min_jerk(t / self.T)
        p = self.p0 + s * (self.p1 - self.p0)
        v = ds / self.T * (self.p1 - self.p0)
        z = (1 - s) * self.z0 + s * self.z1
        return p, v, z / np.linalg.norm(z), _xdes(self.x_des, s)


class VSSegment:
    """Tramo de SERVO VISUAL CONTINUO: el objetivo cartesiano p lo mueve en vivo `update(now, q_meas, dt)` (lo define el ejecutor) segun la medida de la camara; termina cuando finished() es verdadero o vence T.
    Misma interfaz que Segment (sample/p0/p1/z0/z1/x_des/T/gripper/label) para reutilizar el lazo de 30 Hz, las guardas y el registro."""

    def __init__(self, p, z, x, T, label="vs"):
        self.p = np.asarray(p, float).copy(); self.v = np.zeros(3); self.p0 = self.p.copy()
        self.z0 = self.z1 = np.asarray(z, float); self.x_des = np.asarray(x, float); self.T = max(T, 1e-3); self.gripper = None; self.label = label
        self.finished = lambda: False; self.update = None

    @property
    def p1(self): return self.p

    def sample(self, t):
        return self.p.copy(), self.v.copy(), self.z0 / np.linalg.norm(self.z0), self.x_des


class JointSegment:
    """Tramo en espacio articular (min-jerk) para los movimientos grandes/de reorientacion (p.ej. desde 'ready'
    hasta la pose de aproximacion). Evita que el resolved-rate local se atasque en limites/singularidades."""

    def __init__(self, q0, q1, T, gripper=None, label=""):
        self.q0, self.q1, self.T, self.gripper, self.label = np.asarray(q0, float), np.asarray(q1, float), max(T, 1e-3), gripper, label

    def sample_q(self, t):
        s, _ = min_jerk(t / self.T)
        return self.q0 + s * (self.q1 - self.q0)


class ArcSegment:
    """Tramo en ARCO alrededor del eje de pan: coordenadas polares (radio, angulo) interpoladas con min-jerk; el radio sube a via_radius en la mitad (evita pasar cerca de la base
    y reduce el barrido de la muñeca). Misma interfaz que Segment (sample -> p, v, z, x)."""

    def __init__(self, p0, p1, z0, z1, x_des, T, via_radius=None, gripper=None, label=""):
        self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        self.z0, self.z1 = np.asarray(z0, float), np.asarray(z1, float)
        self.x_des, self.T, self.gripper, self.label = x_des, max(T, 1e-3), gripper, label
        self.r0, self.r1 = float(np.hypot(*self.p0[:2])), float(np.hypot(*self.p1[:2]))
        self.a0 = float(np.arctan2(self.p0[1], self.p0[0])); self.da = float((np.arctan2(self.p1[1], self.p1[0]) - self.a0 + np.pi) % (2 * np.pi) - np.pi)    # camino angular corto
        self.bump = 0.0 if via_radius is None else max(0.0, float(via_radius) - 0.5 * (self.r0 + self.r1))

    def _pos(self, s):
        r = (1 - s) * self.r0 + s * self.r1 + self.bump * np.sin(np.pi * s); a = self.a0 + s * self.da
        return np.array([r * np.cos(a), r * np.sin(a), (1 - s) * self.p0[2] + s * self.p1[2]])

    def length(self, n=60):
        P = np.array([self._pos(s) for s in np.linspace(0, 1, n)]); return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))

    def sample(self, t):
        s, ds = min_jerk(t / self.T); e = 1e-4
        p = self._pos(s); dpds = (self._pos(min(s + e, 1.0)) - self._pos(max(s - e, 0.0))) / (min(s + e, 1.0) - max(s - e, 0.0) + 1e-12)
        z = (1 - s) * self.z0 + s * self.z1
        return p, dpds * ds / self.T, z / np.linalg.norm(z), _xdes(self.x_des, s)


def pose_estable(muestras, min_span=.08, tolerance_deg=.15):
    """Tres lecturas de encoder, con tiempo suficiente y sin movimiento significativo."""
    if len(muestras) < 3 or muestras[-1][0]-muestras[0][0] < min_span:
        return False
    return bool(np.degrees(np.ptp([q for _, q in muestras], axis=0)).max() <= tolerance_deg)


class TrackingClock:
    """Tiempo de trayectoria adaptativo; el plazo de seguridad usa reloj real."""

    def __init__(self, duration, lead_limit_rad):
        self.t = 0.0
        self.scale = 1.0
        self.duration = duration
        self.lead_limit = lead_limit_rad

    def advance(self, dt, lead_rad, saturated):
        # Reducir antes del umbral de parada; recuperar gradualmente al seguir bien.
        target = float(np.clip((0.75 - lead_rad / self.lead_limit) / 0.40, 0.1, 1.0))
        if saturated:
            target = min(target, max(0.1, self.scale * 0.85))
        self.scale = min(target, self.scale + 0.6 * dt)
        self.t = min(self.duration, self.t + dt * self.scale)
        return self.t, self.scale


class ClosedLoopController:
    """q_cmd += J_dls^+ ( v_ref + Kp * e ) dt   (accion integral en el comando => sin error estatico por gravedad/holgura)."""

    def __init__(self, kin: SO101Kin, cfg=None):
        self.kin = kin
        c = (cfg or kin.cfg)["control"]["closed_loop"]
        ik = (cfg or kin.cfg)["control"]["ik"]
        self.kp_p, self.kp_o = c["kp_pos"], c["kp_ori"]
        self.vmax, self.dqmax, self.lam = c["max_cart_speed"], c["max_joint_speed"], c["damping"]
        self.wa, self.wr = ik["w_approach"], ik["w_roll"]
        self.q_cmd = None
        self.position_weights = np.ones(3)  # ponderacion local opcional; por defecto no cambia el lazo
        self.max_lead = 0.35            # rad: el comando no se aleja mas que esto de la medida (anti-windup)

    def reset(self, q_meas):
        self.q_cmd = np.array(q_meas, float)

    def accept_sent(self, q_sent):
        """Anti-windup: integrar desde la orden realmente enviada, tras limitarla."""
        self.q_cmd = np.array(q_sent, float).copy()

    def step(self, q_meas, p_ref, v_ref, z_ref, x_ref, dt, ee_pos_meas=None):
        k = self.kin
        q_meas = np.asarray(q_meas, float)
        p_fk, R = k.fk(q_meas)
        Jp, Jr = k.jac(q_meas)
        p = p_fk if ee_pos_meas is None else np.asarray(ee_pos_meas, float)    # realimentacion externa opcional
        e_p = np.asarray(p_ref) - p
        zt, xt = R[:, 2], R[:, 0]
        P = np.eye(3) - np.outer(zt, zt)
        e_a = P @ np.cross(zt, z_ref)
        v_cmd = np.asarray(v_ref) + self.kp_p * e_p
        sp = np.linalg.norm(v_cmd)
        if sp > self.vmax:
            v_cmd *= self.vmax / sp
        w_cmd = self.kp_o * e_a
        rows = [self.position_weights[:, None] * Jp, self.wa * (P @ Jr)]
        rhs = [self.position_weights * v_cmd, self.wa * (P @ w_cmd)]
        if x_ref is not None:
            xd = np.asarray(x_ref, float)
            xd = xd - z_ref * (xd @ z_ref)
            xd /= np.linalg.norm(xd)
            xp = xt - zt * (xt @ zt)
            e_r = np.arctan2(np.cross(xp, xd) @ zt, xp @ xd)
            e_r = (e_r + np.pi / 2) % np.pi - np.pi / 2           # simetria del gripper
            rows.append(self.wr * (zt @ Jr)[None, :])
            rhs.append(np.array([self.wr * self.kp_o * e_r]))
        J, b = np.vstack(rows), np.concatenate(rhs)
        dq = np.linalg.solve(J.T @ J + self.lam**2 * np.eye(5), J.T @ b)
        n = np.max(np.abs(dq))
        if n > self.dqmax:
            dq *= self.dqmax / n
        q = self.q_cmd + dq * dt
        q = np.clip(q, q_meas - self.max_lead, q_meas + self.max_lead)
        q = np.clip(q, k.lo + 0.03, k.hi - 0.03)
        self.q_cmd = q
        return q, dict(pos_err=e_p, ang_err=e_a, p=p)
