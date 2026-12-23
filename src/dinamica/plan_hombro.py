#!/usr/bin/env python3
"""Plan del experimento estatico del hombro. NO toca el robot: comprueba cada paso en MuJoCo y escribe plan_hombro.json.
  PYTHONDONTWRITEBYTECODE=1 python src/dinamica/plan_hombro.py"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

P = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(P / "control"), str(P / "vendor")]
from calibrate_zero_readonly import Contact          # noqa: E402
from mirror_raw_readonly import ARM, CAL, to_model   # noqa: E402
from random_squares import q_to_raw                  # noqa: E402
from so101_kin import SO101Kin, load_config          # noqa: E402

cfg = load_config(); kin = SO101Kin(cfg=cfg); contacto = Contact(kin); mesa = cfg["board"]["top_z_m"] * 1000
APERTURA = kin.model.joint("gripper").range[1]
PLAY_RAW = [2058, 1876, 1979, 3082, 2061]            # final de la ruta park_play_alto
POSTURAS = [(38, -60, 90), (38, -48, 30), (55, -60, 15), (70, -75, 15), (90, -95, 15)]   # (hombro, codo, muneca) grados del modelo
DELTA = 4.0                                          # se llega a cada postura desde -4 y desde +4 grados de hombro
MIN_HOLGURA, MAX_ALTURA = 55.0, 340.0              # mm sobre el tablero (el soporte de la camara NO esta en el modelo)


def torque(q):
    kin.data.qpos[kin.qadr] = q; kin.data.qvel[:] = 0; mujoco.mj_forward(kin.model, kin.data)
    return kin.data.qfrc_bias[kin.dadr].copy()


def punto_mas_alto(q):
    """Vertice mas alto de todas las mallas del robot (mm sobre el tablero)."""
    m, d = kin.model, kin.data
    d.qpos[kin.qadr] = q; mujoco.mj_forward(m, d)
    alto = -1e9
    for g in range(m.ngeom):
        i = m.geom_dataid[g]
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or i < 0:
            continue
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        alto = max(alto, (v @ d.geom_xmat[g].reshape(3, 3)[2]).max() + d.geom_xpos[g][2])
    return alto * 1000 - mesa


def medidas(q):
    holgura = contacto(q, APERTURA)[2] - mesa
    tcp = kin.fk(q)[0] * 1000
    return holgura, tcp, punto_mas_alto(q)


def main():
    inicio = to_model({**dict(zip(ARM, PLAY_RAW)), "gripper": 3900}, cfg, None)[:5]
    pasos = []
    for i, (h, c, m) in enumerate(POSTURAS):
        q = np.radians([0.0, h, c, m, 0.0])
        for lado in (-1, +1):
            antes = q.copy(); antes[1] += np.radians(lado * DELTA)
            pasos.append(dict(q=antes, medir=None))
            pasos.append(dict(q=q, medir=dict(postura=i, desde=lado, grados=[h, c, m], torque_modelo_Nm=np.round(torque(q)[1:4], 4).tolist(), jz_m=np.round(kin.jac(q)[0][2, 1:4], 5).tolist(),
                                                   jz_eje=np.round([np.cross(kin.jac(q)[1][:, j], kin.fk(q)[1][:, 2])[2] for j in (1, 2, 3)], 5).tolist())))
    pasos.append(dict(q=inicio, medir=None))

    previo, peor = inicio, [1e9, 0.0, 0.0]
    for p in pasos:
        for s in np.linspace(0, 1, 60):
            q = previo + s * (p["q"] - previo)
            assert np.all(q >= kin.lo) and np.all(q <= kin.hi), "fuera de limites articulares"
            holgura, tcp, alto = medidas(q)
            peor = [min(peor[0], holgura), max(peor[1], alto), max(peor[2], float(np.hypot(*tcp[:2])))]
        previo = p["q"]
    print("holgura minima %.0f mm | punto mas alto %.0f mm sobre el tablero | alcance maximo %.0f mm desde la base" % tuple(peor))
    assert peor[0] >= MIN_HOLGURA and peor[1] <= MAX_ALTURA, "la trayectoria no cumple los margenes"
    for p in pasos:
        raw = q_to_raw(p.pop("q"), cfg, json.loads(CAL.read_text()))
        p["raw"] = [int(raw[n]) for n in ARM]
    (Path(__file__).parent / "plan_hombro.json").write_text(json.dumps(dict(inicio_raw=PLAY_RAW, pasos=pasos, resumen=peor), indent=1))
    print("plan_hombro.json:", len(pasos), "pasos,", sum(1 for p in pasos if p["medir"]), "mediciones")


if __name__ == "__main__":
    main()
