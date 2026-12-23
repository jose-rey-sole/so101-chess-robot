"""Corrige el error ESTACIONARIO de seguimiento (gravedad/ganancia baja) con el encoder como verdad: accion integral sobre el objetivo.
No toca ningun ajuste del servo (P, par, firmware): solo escribe el registro de posicion objetivo (SRAM), igual que el resto.
  goal_nuevo = goal_actual + gain * (target - posicion_leida),  acotado a +-max_offset cuentas alrededor del target.
El wrist_roll no se corrige (no soporta carga gravitatoria y su raw es fijo)."""
import time
import numpy as np


def refine(d, ids, target_raw, tol=3, max_iter=14, gain=0.8, max_offset=150, settle=0.4, max_current_mA=600, verbose=True, on_read=None):
    """d: Driver (r2/goal/current_mA); ids: {junta: id}; target_raw: {junta: raw objetivo}. -> (pos_final, error_final)"""
    joints = [n for n in ids if n != "wrist_roll"]
    goal = {n: int(d.r2(ids[n], 42) or target_raw[n]) for n in joints}

    def read():
        out = {}
        for n in joints:
            v = [d.r2(ids[n], 56) for _ in range(3)]
            v = [x for x in v if x is not None]
            out[n] = float(np.median(v)) if v else float("nan")
        return out

    pos, err = {}, {}
    for it in range(max_iter):
        time.sleep(settle)
        pos = read()
        if on_read: on_read(pos)
        err = {n: target_raw[n] - pos[n] for n in joints}
        worst = max(abs(e) for e in err.values())
        if verbose:
            print(f"  refinar {it}: error max {worst:5.1f} cuentas |", {n: round(e) for n, e in err.items()})
        if worst <= tol:
            break
        for n in joints:
            new = goal[n] + gain * err[n]
            new = min(max(new, target_raw[n] - max_offset), target_raw[n] + max_offset)
            goal[n] = int(round(new))
            d.goal(ids[n], goal[n])
        for n in joints:                                   # misma proteccion de corriente que el movimiento
            c = d.current_mA(ids[n])
            if c is not None and c > max_current_mA:
                raise RuntimeError(f"sobrecorriente en refinado {n}: {c:.0f} mA")
    return pos, err
