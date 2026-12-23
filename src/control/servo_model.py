"""Modelo identificado de los servos STS3215 (por junta), para simular el lazo y disenar el TVLQR.

  eu     = u_ret - q                                   (u_ret = orden retrasada 'delay' ciclos)
  z     <- clip(z + ki * eu * dt, +-zmax)              (integrador del servo; ki = 0 si I = 0)
  e      = eu + z + c0 + c1 * tau_g(q)                 (tau_g = par gravitatorio del modelo MuJoCo)
  e_ef   = sign(e) * max(|e| - db, 0)                  (zona muerta / friccion)
  v_obj  = clip(a * e_ef, -vmax, vmax)
  v     <- v + clip(v_obj - v, -amax*dt, amax*dt)      (limite de aceleracion)
  q     <- q + v * dt

Los parametros salen de control/sysid.py -> reports/tvlqr/servo_model.json."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
MODEL_JSON = HERE.parent / "reports/tvlqr/servo_model.json"
NAMES = ["a", "db", "c0", "c1", "vmax", "amax", "delay", "ki", "zmax"]
SUB = 3                                            # subpasos de integracion por ciclo


def gravity_torque(kin, Q):
    """par gravitatorio [N m] de las 5 juntas para cada fila de Q (N,5)."""
    Q = np.atleast_2d(Q); d = mujoco.MjData(kin.model); d.qpos[:] = kin.data.qpos; out = np.empty_like(Q)
    for i, q in enumerate(Q):
        d.qpos[kin.qadr] = q; d.qvel[:] = 0
        mujoco.mj_forward(kin.model, d); out[i] = d.qfrc_bias[kin.dadr]
    return out


def steady_z(P, tau):
    """integrador en regimen parado: cancela la carga (hasta zmax); 0 si no hay integrador."""
    return np.where(P["ki"] > 0, np.clip(-(P["c0"] + P["c1"] * tau), -P["zmax"], P["zmax"]), 0.0)


def command_for(P, q, tau):
    """orden que mantiene la junta quieta en q (sin integrador: q - caida; con integrador: lo que el no alcance a cancelar)."""
    return q - (P["c0"] + P["c1"] * tau + steady_z(P, tau))


def step(P, q, v, u, tau, dt, z=0.0):
    """P: dict nombre -> array broadcastable con q. u: orden YA retrasada. -> q, v, z tras dt."""
    h = np.asarray(dt) / SUB
    for _ in range(SUB):
        z = np.clip(z + P["ki"] * (u - q) * h, -P["zmax"], P["zmax"])
        e = u - q + z + P["c0"] + P["c1"] * tau
        ee = np.sign(e) * np.maximum(np.abs(e) - P["db"], 0.0)
        vo = np.clip(P["a"] * ee, -P["vmax"], P["vmax"])
        v = v + np.clip(vo - v, -P["amax"] * h, P["amax"] * h)
        q = q + v * h
    return q, v, z


def delayed(U, k, delay):
    """orden efectiva en el ciclo k con retardo fraccionario (en ciclos). U: lista/array indexable por ciclo (primer eje)."""
    n = np.floor(delay).astype(int); f = delay - n
    U = np.asarray(U)
    i0 = np.clip(k - n, 0, None); i1 = np.clip(k - n - 1, 0, None)
    j = np.arange(U.shape[1])
    return (1 - f) * U[i0, j] + f * U[i1, j]


class Plant:
    """Planta simulada de las 5 juntas (con cuantizacion del encoder y de la orden, como en el robot)."""
    TICK = 2 * np.pi / 4096

    def __init__(self, kin, params, q0, u0=None, quant=True):
        self.kin, self.P, self.quant = kin, {n: np.array(params[n], float) for n in NAMES}, quant
        self.q = np.array(q0, float); self.v = np.zeros(5); u0 = self.q if u0 is None else np.array(u0, float)
        self.z = steady_z(self.P, gravity_torque(kin, self.q)[0]) * np.ones(5)
        self.U = [u0.copy()] * 6

    def read(self):
        return np.round(self.q / self.TICK) * self.TICK if self.quant else self.q.copy()

    def write(self, u, dt):
        u = np.round(u / self.TICK) * self.TICK if self.quant else np.array(u, float)
        self.U = self.U[1:] + [u]
        ue = delayed(self.U, len(self.U) - 1, np.broadcast_to(self.P["delay"], 5))
        tau = gravity_torque(self.kin, self.q)[0]
        self.q, self.v, self.z = step(self.P, self.q, self.v, ue, tau, dt, self.z)


def load(path=MODEL_JSON):
    j = json.loads(Path(path).read_text())
    P = {n: np.array(j["params"].get(n, [0.0] * 5), float) for n in NAMES}          # modelos antiguos: sin integrador
    order = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    P["servo_i"] = np.array([float(g.get("I", 0)) if isinstance(g := j.get("p", {}).get(n), dict) else 0.0 for n in order])      # I configurada en el servo (aunque el modelo no la represente)
    return P


def perturb(params, rng, scale=1.0):
    """planta 'distinta de la de diseno' para medir robustez: ganancia +-25 %, zona muerta x0.5..1.8, caida +-0.4 deg, retardo +0..1 ciclo."""
    p = {n: params[n].copy() for n in NAMES}
    p["a"] *= 1 + scale * rng.uniform(-0.25, 0.25, 5)
    p["db"] *= rng.uniform(max(0.1, 1 - 0.5 * scale), 1 + 0.8 * scale, 5)
    p["c0"] += scale * np.radians(rng.uniform(-0.4, 0.4, 5))
    p["c1"] *= 1 + scale * rng.uniform(-0.3, 0.3, 5)
    p["vmax"] *= 1 + scale * rng.uniform(-0.1, 0.05, 5)
    p["delay"] = p["delay"] + scale * rng.uniform(0, 1.0, 5)
    p["ki"] *= np.clip(1 + scale * rng.uniform(-0.3, 0.3, 5), 0, None); p["zmax"] *= np.clip(1 + scale * rng.uniform(-0.2, 0.2, 5), 0, None)
    return p
