"""Salida directa desde PARK: elevar sin pan, girar arriba y acercarse en plano radial.
Geometria y perfiles puros; no abre puertos serie ni camaras.
"""
import numpy as np
from controller import JointSegment, pose_estable


class DirectSegment(JointSegment):
    sampled = True  # T ya esta en segundos reales: no multiplicar por speed/giro_speed.
    direct = True

    def __init__(self, q0, q1, label, high, gripper=None, gate_mm=None, joint_tolerance_deg=5., perfil=None):
        self.high = high
        self.gate_mm = gate_mm
        self.joint_tolerance_deg = joint_tolerance_deg
        velocity, accel = perfil or ((3.2, 14.) if high else (.45, 2.))
        self.max_rate = velocity
        delta = float(np.max(np.abs(q1-q0)))
        duration = max(.35, 1.875*delta/velocity, np.sqrt(5.774*delta/accel))
        super().__init__(q0.copy(), q1.copy(), duration, gripper=gripper, label=label)


def fase_confirmada(segment, q_meas, contact, top_z, history, *, apertura=None):
    if np.max(np.abs(q_meas-segment.q1)) > np.radians(segment.joint_tolerance_deg):
        return False
    if segment.gate_mm is not None:
        punto = contact(q_meas) if apertura is None else contact(q_meas, apertura)
        if punto[2] - top_z * 1000 < segment.gate_mm:
            return False
    return pose_estable(history, min_span=.10, tolerance_deg=.15)


def altura_minima_preagarre(altura_pieza_mm, *, planificado=False):
    """Reserva 2 mm en la referencia y acepta la holgura medida sobre la pieza."""
    return max(40., altura_pieza_mm + (2. if planificado else .5))


def plan_directo(q_start, q_hover, kin, contact, top_z, gripper, *, park_referencia=None, salida_rapida=False):
    """Busca una postura alta sin variar pan/roll en la elevacion. No gira abajo."""
    floor = top_z*1000
    low_start = contact(q_start,gripper)[2]-floor
    elevar_despacio = low_start < 80.
    park_recuperable = (
        park_referencia is not None and low_start >= 5.
        and abs(q_start[0] - park_referencia[0]) < np.deg2rad(5)
        and np.all(np.abs(q_start[1:4] - park_referencia[1:4]) < np.deg2rad(25))
    )
    if elevar_despacio and not park_recuperable:
        raise RuntimeError('Salida directa: el brazo no esta en PARK/pose alta; recuperar primero una pose alta')
    best = None
    candidates = [(0,-10,0),(10,-20,10),(45,-75,60),(60,-90,60),(75,-95,50),(80,-100,60)]
    for angles in candidates:
        lifted=q_start.copy();lifted[1:4]=np.radians(angles)
        rotated=lifted.copy();rotated[0]=q_hover[0];rotated[4]=q_hover[4]
        if any(np.any(q<kin.lo+.03) or np.any(q>kin.hi-.03) for q in (lifted,rotated)):
            continue
        def heights(a,b):
            return np.array([contact(a+(b-a)*s,gripper)[2]-floor for s in np.linspace(0,1,61)])
        up=heights(q_start,lifted);turn=heights(lifted,rotated)
        if up.min()<low_start-1. or up[-1]<155. or turn.min()<150.:
            continue
        approach=heights(rotated,q_hover)
        if approach.min()<max(45.,approach[-1]-1.):
            continue
        perfil_alto = (4.2, 20.) if salida_rapida else None
        parts=[DirectSegment(q_start,lifted,'elevar antes de girar',not elevar_despacio,gripper,140.,
                             perfil=perfil_alto if not elevar_despacio else None),
               DirectSegment(lifted,rotated,'giro alto',True,gate_mm=140., perfil=perfil_alto)]
        # El acercamiento conserva el pan ya orientado y frena hasta velocidad
        # cero sobre la pieza. Los tres tramos usan el mismo tope de transito.
        parts.append(DirectSegment(rotated,q_hover,'a hover origen',True,
                                   gate_mm=max(45.,float(approach[-1])-5.)))
        duration=sum(s.T for s in parts)
        if best is None or duration<best[0]:
            best=duration,parts,angles,float(turn.min())
    if best is None:
        raise RuntimeError('Salida directa: no hay elevacion/giro/approximacion con altura suficiente')
    duration,parts,angles,clearance=best
    return parts,dict(seconds=duration,posture_deg=list(angles),min_turn_height_mm=clearance)


def limitar_referencia(segment, clock, q_meas, previous_t):
    """Margen suave de seguimiento: 9 grados arriba, 8 al llegar; paro sigue en 14."""
    limit_deg = 8. if segment.label == "a hover origen" else 9.
    if np.max(np.abs(segment.sample_q(clock.t)-q_meas)) > np.radians(limit_deg):
        clock.t = previous_t
        clock.scale = min(clock.scale,.25)
        return True
    return False


def plan_regreso_directo(q_actual, q_park, kin, contact, top_z, gripper, *, rapido=False, con_pieza=False):
    """Invierte el corredor alto y reserva la velocidad rápida para el brazo vacío."""
    ida, _ = plan_directo(q_park, q_actual, kin, contact, top_z, gripper)
    acercamiento, giro, subida = reversed(ida)
    desde = acercamiento.q1
    fases = []
    rapido = rapido and not con_pieza
    if rapido:
        # Separa el despegue corto junto al tablero del tramo libre del ascenso.
        muestras = np.linspace(desde, acercamiento.q0, 61)
        alturas = np.array([contact(q, gripper)[2] - top_z * 1000 for q in muestras])
        libres = np.flatnonzero(np.minimum.accumulate(alturas[::-1])[::-1] >= 82.)
        if len(libres) and libres[0] > 0:
            encima = muestras[libres[0]]
            fases.append(DirectSegment(desde, encima, "retirada corta para PARK", False, gate_mm=71.))
            desde = encima
    nombres = ("elevar con captura", "girar con captura", "llegar a PARK con captura") if con_pieza else (
        "elevar para PARK", "giro hacia PARK", "descenso a PARK"
    )
    return fases + [
        DirectSegment(desde, acercamiento.q0, nombres[0], rapido, gate_mm=140.),
        DirectSegment(giro.q1, giro.q0, nombres[1], True, gate_mm=140.,
                      perfil=(1.0, 3.) if con_pieza else None),
        DirectSegment(subida.q1, subida.q0, nombres[2], rapido, joint_tolerance_deg=1.),
    ]
