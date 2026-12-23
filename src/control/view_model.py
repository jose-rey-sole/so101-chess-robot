#!/usr/bin/env python3
"""Abre el visor interactivo de MuJoCo con la escena completa (brazo, tablero y piezas). NO se conecta al robot.
  .venv/bin/python control/view_model.py [--key ready|fusion_zero] [--q lift elbow wflex pan roll en grados]
Raton: izquierdo = girar, derecho = desplazar, rueda = zoom. Doble clic selecciona un cuerpo. Panel izquierdo: 'Joint' para mover las juntas a mano."""
import argparse, sys
from pathlib import Path
import numpy as np, mujoco, mujoco.viewer

HERE = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--key", default="ready", choices=["ready", "fusion_zero"])
ap.add_argument("--q", type=float, nargs=5, metavar=("PAN", "LIFT", "ELBOW", "WFLEX", "ROLL"), help="juntas en grados (sobrescribe el keyframe)")
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(str(HERE.parents[1] / "hardware/model/scene_chess.xml")); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key(a.key).id)
if a.q:
    for n, v in zip(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], a.q):
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = np.radians(v)
mujoco.mj_forward(m, d)
print(f"modelo cargado: {m.nbody} cuerpos, {m.njnt} juntas | pose: {a.key if not a.q else a.q} | TCP (mm):",
      np.round(d.site_xpos[m.site('tcp').id] * 1000, 1))
mujoco.viewer.launch(m, d)
