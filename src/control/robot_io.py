"""Capa de E/S: el MISMO controlador corre contra la simulacion (SimIO) o el robot real (LeRobotIO).

Convencion del vector q (6,):  [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
en el marco del MODELO (radianes de Fusion/MuJoCo; gripper = angulo del piñon, 0 = cerrado).
"""
from __future__ import annotations
import time
from abc import ABC, abstractmethod
import numpy as np
import mujoco

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class RobotIO(ABC):
    @abstractmethod
    def read_q(self) -> np.ndarray: ...

    @abstractmethod
    def write_q(self, q: np.ndarray) -> None: ...

    def close(self): ...


# ------------------------------------------------------------------------------------------ simulacion
class SimIO(RobotIO):
    """Envuelve MjModel/MjData. `calib_err_rad` simula un cero mal calibrado en cada junta del brazo:
    el servo "cree" estar en q pero esta en q+err  ->  FK por encoders falla; solo la realimentacion externa (vision) lo ve."""

    def __init__(self, model, data, substeps=5, calib_err_rad=None, enc_noise_rad=0.0, seed=0):
        self.m, self.d, self.substeps = model, data, substeps
        self.err = np.zeros(6) if calib_err_rad is None else np.r_[np.asarray(calib_err_rad, float), 0.0]
        self.noise = enc_noise_rad
        self.rng = np.random.default_rng(seed)
        j = [model.joint(n).id for n in ARM + ["gripper"]]
        self.qadr = [model.jnt_qposadr[i] for i in j]
        self.act = [model.actuator(f"act_{n}").id for n in ARM + ["gripper"]]
        self.tcp = model.site("tcp").id

    def read_q(self):
        q = self.d.qpos[self.qadr].copy() - self.err
        return q + self.rng.normal(0, self.noise, 6) if self.noise else q

    def write_q(self, q):
        self.d.ctrl[self.act] = np.asarray(q, float) + self.err
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)

    def tcp_truth(self):
        return self.d.site_xpos[self.tcp].copy()


# ------------------------------------------------------------------------------------------ robot real
class LeRobotIO(RobotIO):
    """SO-101 real via LeRobot (bus Feetech STS3215). Requiere:  pip install lerobot  (+ extra 'feetech').

    Mapa:  q_model = sign * deg2rad(deg) + offset_rad       (config.yaml -> real_robot.joint_map)
           gripper: lerobot 0..100  <->  piñon 0..5.555 rad (lineal)
    !!! Verifica signos/offsets con control/mirror_real_to_sim.py ANTES de mandar movimientos !!!
    """

    def __init__(self, cfg, max_speed=None, max_step=None):
        rr = cfg["real_robot"]
        try:   # la ruta cambio entre versiones de LeRobot
            from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        except ImportError:
            from lerobot.common.robots.so101_follower import SO101Follower, SO101FollowerConfig
        self.cfg = SO101FollowerConfig(port=rr["port"], id=rr["robot_id"], use_degrees=rr.get("use_degrees", True))
        self.robot = SO101Follower(self.cfg)
        self.robot.connect()
        self.sign = np.array([rr["joint_map"][n]["sign"] for n in ARM], float)
        self.off = np.array([rr["joint_map"][n]["offset_rad"] for n in ARM], float)
        gr = rr["gripper"]
        self.g_l, self.g_m = np.array(gr["lerobot_range"], float), np.array(gr["model_range_rad"], float)
        self.vmax = max_speed or rr.get("max_joint_speed_rad_s", 1.0)
        self.max_step = max_step or rr.get("max_step_rad", 0.05)
        self._last_cmd = None
        self._t_last = time.time()

    def read_q(self):
        obs = self.robot.get_observation()
        deg = np.array([obs[f"{n}.pos"] for n in ARM], float)
        q = self.sign * np.deg2rad(deg) + self.off
        g = np.interp(obs["gripper.pos"], self.g_l, self.g_m)
        return np.r_[q, g]

    def write_q(self, q):
        q = np.asarray(q, float)
        now = time.time()
        dt = max(now - self._t_last, 1e-3)
        self._t_last = now
        cur = self.read_q() if self._last_cmd is None else self._last_cmd
        step = np.clip(q - cur, -min(self.max_step, self.vmax * dt), min(self.max_step, self.vmax * dt))
        step[5] = np.clip(q[5] - cur[5], -0.4, 0.4)
        qs = cur + step
        self._last_cmd = qs
        deg = np.rad2deg((qs[:5] - self.off) / self.sign)
        act = {f"{n}.pos": float(v) for n, v in zip(ARM, deg)}
        act["gripper.pos"] = float(np.interp(qs[5], self.g_m, self.g_l))
        self.robot.send_action(act)

    def disable_torque(self):
        """Libera los servos (se pueden mover a mano). Util para calibrar/espejar."""
        self.robot.bus.disable_torque()

    def enable_torque(self):
        self.robot.bus.enable_torque()

    def close(self):
        self.robot.disconnect()
