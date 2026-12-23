"""Holgura de la pinza con las piezas vecinas del MJCF del tablero imantado."""
from pathlib import Path

import mujoco
import numpy as np


class HolguraDescenso:
    def __init__(self, board, vecinos, compensacion_xy):
        ruta = Path(__file__).resolve().parents[2] / "hardware/model/robot_workspace/robot_workspace.xml"
        self.model = m = mujoco.MjModel.from_xml_path(str(ruta))
        self.data = d = mujoco.MjData(m)
        joints = ("J_shoulder_pan", "J_shoulder_lift", "J_elbow_flex", "J_wrist_flex",
                  "J_wrist_roll_Robonine", "J_engranaje", "J_dedo_1", "J_dedo_2")
        self.adr = [m.joint(n).qposadr.item() for n in joints]
        self.cierre = m.joint("J_engranaje").range[1]
        self.carrera = m.joint("J_dedo_1").range[1]
        cuerpos = {}
        for i in range(m.nbody):
            if m.body_jntnum[i] and m.jnt_type[m.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE:
                tipo = m.body(i).name.split("_", 1)[0]
                cuerpos.setdefault(tipo, []).append(i)
                d.qpos[m.jnt_qposadr[m.body_jntadr[i]] + 2] = -1.
        tipos = dict(pawn="peon", rook="torre", knight="caballo",
                     bishop="alfil", queen="dama", king="rey")
        self.vecinos = {}
        for casilla, tipo in vecinos.items():
            disponibles = cuerpos[tipos[tipo]]
            if not disponibles:
                raise RuntimeError(f"Holgura CAD: faltan instancias de {tipo} en la escena")
            cuerpo = disponibles.pop()
            pos = board.square_center(casilla).copy()
            pos[:2] += compensacion_xy
            adr = m.jnt_qposadr[m.body_jntadr[cuerpo]]
            d.qpos[adr:adr + 3] = pos
            for geom in range(m.body_geomadr[cuerpo], m.body_geomadr[cuerpo] + m.body_geomnum[cuerpo]):
                if m.geom_contype[geom]:
                    self.vecinos[geom] = casilla
        self.pinza = [i for i in range(m.ngeom) if m.geom_contype[i]
                      and m.body(m.geom_bodyid[i]).name in ("pinza", "dedo_1", "dedo_2")]

    def comprobar(self, q, apertura, *, margen_mm=2.):
        """Comprueba la distancia entre la pinza y cada malla vecina."""
        margen = margen_mm / 1000.
        alcance = margen + .001
        cierre = self.cierre - np.clip(apertura, 0, self.cierre)
        avance = self.carrera * cierre / self.cierre
        m, d = self.model, self.data
        d.qpos[self.adr] = [*q, cierre, avance, -avance]
        mujoco.mj_kinematics(m, d)
        for vecino, casilla in self.vecinos.items():
            for dedo in self.pinza:
                radio = m.geom_rbound[vecino] + m.geom_rbound[dedo] + alcance
                delta = d.geom_xpos[vecino] - d.geom_xpos[dedo]
                if delta @ delta > radio * radio:
                    continue
                libre = mujoco.mj_geomDistance(m, d, dedo, vecino, alcance, None)
                if libre < margen:
                    raise RuntimeError(f"Holgura CAD: {libre*1000:.1f} mm hasta {casilla} (mínimo {margen_mm:g} mm)")
