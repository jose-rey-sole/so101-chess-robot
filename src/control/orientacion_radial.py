"""Transporta la orientacion con el azimut del TCP; mantiene inclinacion radial."""
import numpy as np


def inclinar_sobre_eje_de_cierre(orientacion, grados):
    """Devuelve el eje de aproximación inclinado alrededor del eje de los dedos."""
    angulo = np.radians(grados)
    x, z = orientacion[:, 0], orientacion[:, 2]
    return np.cos(angulo) * z + np.sin(angulo) * np.cross(x, z)


def transportar_orientacion(p0,p1,R0):
    p0,p1,R0=np.asarray(p0,float),np.asarray(p1,float),np.asarray(R0,float)
    if min(np.linalg.norm(p0[:2]),np.linalg.norm(p1[:2]))<.05:raise ValueError('Radio demasiado pequeno')
    yaw=np.arctan2(p1[1],p1[0])-np.arctan2(p0[1],p0[0]);c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])@R0
