"""Incrementos cartesianos acotados para aplicar entre esperas de asentamiento."""
import numpy as np


def incremento_articular(J, error_m, gain=.4, max_step_m=.00025,
                         max_joint_rad=np.radians(.12)):
    J = np.asarray(J, float)
    error = np.asarray(error_m, float)
    if J.shape != (3, 5) or error.shape != (3,) or not np.isfinite(J).all() or not np.isfinite(error).all():
        raise ValueError('Jacobiano o error invalido')
    if np.linalg.svd(J, compute_uv=False)[-1] < .02:
        raise RuntimeError('Postura mal condicionada para correccion local')
    step = gain * error
    step *= min(1., max_step_m / max(np.linalg.norm(step), 1e-12))
    dq = J.T @ np.linalg.solve(J @ J.T + .005**2 * np.eye(3), step)
    dq *= min(1., max_joint_rad / max(np.max(abs(dq)), 1e-12))
    return dq
