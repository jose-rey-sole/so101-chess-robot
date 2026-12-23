#!/usr/bin/env python3
"""Disena y verifica las trayectorias de excitacion (series de Fourier) para identificar la dinamica. NO toca el robot.
  PYTHONDONTWRITEBYTECODE=1 python src/dinamica/excitacion.py
Niveles: lento, medio, rapido (para ajustar) y validacion (otra semilla, no entra en el ajuste). Escribe exc_<nivel>.npz."""
import json
from pathlib import Path

import mujoco
import numpy as np

import plan_hombro as P

AQUI = Path(__file__).resolve().parent
kin = P.kin
HZ, DUR, RAMPA = 100, 20.0, 2.5
Q0 = np.radians([0, 65, -75, 35, 0])
AMPL = np.radians([45, 14, 18, 28, 45])                 # desviacion maxima de cada junta respecto a Q0
NIVELES = dict(lento=(0.5, 2.0, 1), medio=(1.0, 5.0, 2), rapido=(1.6, 9.0, 3), validacion=(1.2, 7.0, 11))   # (rad/s, rad/s2, semilla)
ARMONICOS = np.array([1, 2, 4, 7, 11, 16])              # x 0.05 Hz
MIN_Z, MAX_Z, MAX_R = 70.0, 345.0, 390.0                # mm sobre el tablero / desde el eje de la base


def serie(rng, vmax, amax):
    t = np.arange(0, DUR, 1 / HZ)
    s = np.clip(np.minimum(t, DUR - t) / RAMPA, 0, 1)
    ventana = s ** 3 * (10 - 15 * s + 6 * s * s)         # arranca y termina quieto
    q = np.zeros((len(t), 5))
    for j in range(5):
        peso = rng.uniform(0.4, 1.0, len(ARMONICOS)) / ARMONICOS ** rng.uniform(0.3, 1.0)
        fase = rng.uniform(0, 2 * np.pi, len(ARMONICOS))
        x = ventana * sum(p * np.sin(2 * np.pi * k / DUR * t + f) for p, k, f in zip(peso, ARMONICOS, fase))
        v = np.gradient(x, 1 / HZ); a = np.gradient(v, 1 / HZ)
        escala = min(AMPL[j] / np.abs(x).max(), vmax / np.abs(v).max(), amax / np.abs(a).max())
        q[:, j] = Q0[j] + escala * x
    return t, q


def vertices_moviles():
    m, out = kin.model, []
    for g in range(m.ngeom):
        i = m.geom_dataid[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and i >= 0 and m.geom_bodyid[g] > 2:      # sin la base ni la pieza que solo gira sobre ella
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            out.append((g, v[:: max(1, len(v) // 400)]))
    return out


VERT = vertices_moviles()


def espacio(q):
    """-> (punto mas bajo, mas alto, mas lejano) en mm."""
    d = kin.data; d.qpos[kin.qadr] = q; mujoco.mj_forward(kin.model, d)
    P_ = np.vstack([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in VERT]) * 1000
    return P_[:, 2].min() - P.mesa, P_[:, 2].max() - P.mesa, np.hypot(P_[:, 0], P_[:, 1]).max()


def choques(q):
    d = kin.data; d.qpos[kin.qadr] = q; mujoco.mj_forward(kin.model, d)
    return {tuple(sorted((kin.model.geom_bodyid[c.geom1], kin.model.geom_bodyid[c.geom2]))) for c in d.contact[:d.ncon] if c.dist < -0.001}


def informacion(q):
    """D-optimalidad del regresor por junta [aceleracion, velocidad, signo, gravedad, 1]."""
    v = np.gradient(q, 1 / HZ, axis=0); a = np.gradient(v, 1 / HZ, axis=0)
    g = []
    for qi in q[::10]:
        g.append(P.torque(qi))
    g = np.array(g)
    total = 0.0
    for j in range(5):
        X = np.c_[a[::10, j], v[::10, j], np.tanh(v[::10, j] / 0.05), g[:, j], np.ones(len(g))]
        X = X / np.array([5.0, 1.0, 1.0, 0.5, 1.0])
        total += np.linalg.slogdet(X.T @ X / len(X) + 1e-9 * np.eye(5))[1]
    return total


def main():
    base = choques(Q0)
    inicio = P.to_model({**dict(zip(P.ARM, P.PLAY_RAW)), "gripper": 3900}, P.cfg, None)[:5]
    for nombre, (vmax, amax, semilla) in NIVELES.items():
        rng = np.random.default_rng(semilla)
        mejor = None
        for _ in range(60):
            t, q = serie(rng, vmax, amax)
            if np.any(q < kin.lo + 0.1) or np.any(q > kin.hi - 0.1):
                continue
            nota = informacion(q)
            if mejor and nota <= mejor[0]:
                continue
            zs = np.array([espacio(qi) for qi in q[::8]])
            if zs[:, 0].min() < MIN_Z or zs[:, 1].max() > MAX_Z or zs[:, 2].max() > MAX_R:
                continue
            if any(choques(qi) - base for qi in q[::8]):
                continue
            mejor = (nota, t, q, zs)
        assert mejor, f"ninguna trayectoria segura para {nombre}"
        nota, t, q, zs = mejor
        for s in np.linspace(0, 1, 60):                   # tramo de ida desde PLAY
            z = espacio(inicio + s * (Q0 - inicio))
            assert z[0] >= MIN_Z and z[1] <= MAX_Z and not (choques(inicio + s * (Q0 - inicio)) - base)
        v = np.gradient(q, 1 / HZ, axis=0); a = np.gradient(v, 1 / HZ, axis=0)
        cal = json.loads(P.CAL.read_text())
        crudo = np.array([[P.q_to_raw(qi, P.cfg, cal)[n] for n in P.ARM] for qi in q])
        np.savez(AQUI / f"exc_{nombre}.npz", t=t, q=q, raw=crudo, play_raw=P.PLAY_RAW)
        print(f"{nombre:10s}: vel max {np.abs(v).max():.2f} rad/s, acel max {np.abs(a).max():.1f} rad/s2 | bajo {zs[:,0].min():.0f} mm, alto {zs[:,1].max():.0f} mm, alcance {zs[:,2].max():.0f} mm | recorrido por junta (deg) {np.round(np.degrees(q.max(0)-q.min(0))).astype(int).tolist()}")


if __name__ == "__main__":
    main()
