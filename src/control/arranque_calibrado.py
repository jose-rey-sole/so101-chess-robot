"""Lectura robusta y validacion previa a cualquier escritura en motores."""
import numpy as np


def leer_arranque(driver, ids, arm, calibration):
    samples=[{n:driver.r2(i,56) for n,i in ids.items()} for _ in range(5)]
    raw={}
    for n in ids:
        values=[row[n] for row in samples if row[n] is not None and 0<=row[n]<=4095]
        if len(values)<3:
            raise RuntimeError(f'Arranque: lectura inestable de {n}; no activo motores')
        raw[n]=int(round(float(np.median(values))))
    for n in arm:
        if n=='wrist_roll':continue
        lo,hi=calibration[n]['range_min'],calibration[n]['range_max']
        if not lo<=raw[n]<=hi:
            raise RuntimeError(f'Arranque: {n} mide {raw[n]}, fuera de {lo}..{hi}; recuperar PARK antes de continuar. No activo motores')
    return raw
