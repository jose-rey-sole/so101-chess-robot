"""Brazo gemelo en MuJoCo con la dinamica medida. Habla igual que el bus del robot (leer / objetivo / registro / escribir),
asi que el MISMO ejecutor y el MISMO Slotine-Li que mueven el robot corren contra el, con reloj simulado."""
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.append(str(AQUI.parent / "libs_mujoco"))             # al final: numpy sigue siendo el del sistema
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dinamica"))
import mujoco                              # noqa: E402
from control_run import a_rad, a_raw      # noqa: E402

XML = Path(__file__).resolve().parents[3] / "hardware/model/so101_robonine.xml"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
H, PAR_MAX = 0.0005, 2.9                   # s de paso; Nm que da un STS3215 de 12 V


def parametros(archivo=AQUI / "parametros.json"):
    d = json.loads(Path(archivo).read_text())
    return {n: np.array(d["P"])[:, i] for i, n in enumerate(d["nombres"])}


class BrazoGemelo:
    def __init__(self, raw0, p=None, ruido=0.0, semilla=0):
        self.p = parametros() if p is None else p
        m = mujoco.MjModel.from_xml_path(str(XML))
        m.opt.timestep = H
        m.geom_contype[:] = 0; m.geom_conaffinity[:] = 0
        j = [m.joint(n).id for n in ARM]
        self.iq, self.iv = m.jnt_qposadr[j].copy(), m.jnt_dofadr[j].copy()
        m.dof_damping[self.iv] = self.p["B"]; m.dof_armature[self.iv] = self.p["J"]; m.dof_frictionloss[self.iv] = 0
        for n in ARM:                                             # el servo lo calcula esta clase, no el actuador del XML
            a = m.actuator("act_" + n).id
            m.actuator_gainprm[a] = 0; m.actuator_biasprm[a] = 0
        self.m, self.d = m, mujoco.MjData(m)
        q0 = a_rad(np.asarray(raw0, float))
        self.d.qpos[self.iq] = q0
        mujoco.mj_forward(self.m, self.d)
        self.ordenes, self.z, self.t = [(-1.0, q0, np.zeros(5))], np.zeros(5), 0.0
        self.regs, self.rng, self.ruido = {}, np.random.default_rng(semilla), ruido
        self._avanzar(1.0)                                        # que se asiente bajo su propio peso

    def _paso(self):
        p, d = self.p, self.d
        q, v = d.qpos[self.iq], d.qvel[self.iv]
        U = np.empty(5); dU = np.empty(5)
        for j in range(5):                                        # la orden llega al motor con retraso Td
            limite = d.time - p["Td"][j]
            for t, u, du in reversed(self.ordenes):
                if t <= limite:
                    break
            U[j], dU[j] = u[j], du[j]
        e = U - q
        e = np.sign(e) * np.maximum(np.abs(e) - p["zm"], 0.0)
        carga = np.abs(d.qfrc_bias[self.iv])
        Fv = (p["F"] + p["G"] * carga) * (1 + p["S"] * np.exp(-((v / p["vs"]) ** 2)))
        self.z = np.clip(self.z + H * v / p["delta"], -1, 1)
        tau = np.clip(e / p["a"] + p["Du"] * dU - p["o"] - Fv * self.z, -PAR_MAX, PAR_MAX)
        d.qfrc_applied[self.iv] = tau
        mujoco.mj_step(self.m, d)

    def _avanzar(self, s):
        self.t += s
        while self.d.time < self.t - H / 2:
            self._paso()

    # --- reloj simulado para el ejecutor
    def reloj(self):
        return self.t

    def dormir(self, s):
        self._avanzar(s)

    # --- interfaz del bus
    def leer(self):
        raw = a_raw(self.d.qpos[self.iq])
        if self.ruido:
            raw = raw + self.rng.normal(0, self.ruido, 5)
        return [(float(v), 0, 0, 123, 35, 100.0) for v in np.round(raw)]

    def objetivo(self, raw):
        u = a_rad(np.asarray(raw, float))
        t, anterior, _ = self.ordenes[-1]
        self.ordenes.append((self.d.time, u, (u - anterior) / 0.01))
        del self.ordenes[:-40]

    def registro(self, i, addr, n=1):
        return self.regs.get((i, addr), 2958 if addr == 56 else 0)

    def escribir(self, i, addr, n, v):
        self.regs[(i, addr)] = int(v)

    def cerrar(self):
        pass
