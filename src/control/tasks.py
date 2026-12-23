"""Planificador de tareas de alto nivel: pick & place de una pieza -> lista de segmentos cartesianos."""
from __future__ import annotations
import numpy as np
from controller import Segment, JointSegment, ArcSegment


def _dur(a, b, v=0.10, tmin=0.7):
    return max(tmin, float(np.linalg.norm(np.asarray(a) - np.asarray(b))) / v)


def plan_pick_place(kin, board, cfg, src_xy, dst_xy, piece_h, p_start, z_start,
                    closing_axis=(1.0, 0.0, 0.0), q0=None, margin=0.08,
                    tilts_deg=tuple(range(0, 41)), extra_h=0.0, separate_tilts=False, via_radius=None, closing_mode="world", z_grasp=None, vertical_hover=False, place_dz=0.002, preload=0.0, liftoff_out=0.0, safe_q=None, feasibility_cache=None, src_tilt_deg=None):
    """Centros XY en el mundo y altura de pieza en metros. Con dst_xy=None termina tras levantar la pieza.
    Devuelve (segmentos, info). Cada Segment lleva el comando de gripper (rad del piñon) a aplicar al iniciar."""
    g = cfg["control"]["grasp"]
    z_g = max(board.top_z + 0.021, min(board.top_z + g["grasp_z_above_board_m"], board.top_z + piece_h - 0.008))  # centro del pad
    if z_grasp is not None: z_g = float(z_grasp)                       # altura de agarre elegida (m, absoluta del TCP)
    z_place = z_g + place_dz                                           # altura de suelta respecto al agarre (m): +2 mm por defecto; con vecinas ~-0.5 mm = base apoyada, sin caida
    x_cl = np.asarray(closing_axis, float)
    info = {}

    # Inclinacion UNICA para todo el movimiento (agarre, transporte y suelta): la pieza viaja sin que cambie la
    # orientacion de la pinza. Se busca la minima inclinacion (respecto a la vertical, hacia afuera) con IK factible
    # y margen a los limites en las 4 poses (agarre/aproximacion en origen y destino).
    h = max(0.03, board.top_z + piece_h + 0.002 + 0.015 - z_g)      # el borde inferior del pad libra la pieza + 2 mm
    h += extra_h                                                     # holgura extra de aproximacion (0 = comportamiento original)
    pts = {"s": np.array([src_xy[0], src_xy[1], z_g])}
    if dst_xy is not None:
        pts["d"] = np.r_[dst_xy, z_place]
    chosen = None
    feasible = {} if feasibility_cache is None else feasibility_cache
    def xc(k):
        # cierre 'tangencial': el eje de cierre de los pads es HORIZONTAL y perpendicular al plano radial -> la inclinacion (radial) es un giro alrededor del eje de cierre y las caras de los pads siguen verticales
        if closing_mode != "tangential": return x_cl
        p = pts[k]; u = p[:2] / (np.linalg.norm(p[:2]) + 1e-9); x = np.array([-u[1], u[0], 0.0]); return x if x[0] >= 0 else -x
    xcl_k = {k: xc(k) for k in pts}
    def ok_tilt(k, tilt):
        p = pts[k]; u = p[:2] / (np.linalg.norm(p[:2]) + 1e-9)
        zk = np.array([u[0] * np.sin(tilt), u[1] * np.sin(tilt), -np.cos(tilt)])
        for pp in (p, (p + np.array([0.0, 0.0, h])) if vertical_hover else (p - h * zk)):
            key = (np.asarray(pp).tobytes(), zk.tobytes(), xcl_k[k].tobytes(),
                   None if q0 is None else np.asarray(q0).tobytes(), float(margin))
            if key not in feasible:
                _, inf = kin.ik_multi(pp, zk, xcl_k[k], q0=q0, tries=10, margin=margin, first_success=True)
                feasible[key] = bool(inf["ok"])
            if not feasible[key]: return None
        return zk
    _solve_tilt = ok_tilt
    tilt_cache = {}
    def _ok_raw(k, tilt):
        # La misma inclinacion se consulta como candidata y como margen del grado siguiente.
        # Cache local: no cruza cambios de pieza, altura, pose, calibracion ni margen.
        key = (k, round(float(tilt), 12))
        if key not in tilt_cache:
            tilt_cache[key] = _solve_tilt(k, tilt)
        return tilt_cache[key]
    def ok_tilt(k, tilt, _extra=np.radians(1.0)):
        # margen de robustez: la inclinacion elegida debe seguir siendo factible 1 grado MAS PEGADA a la vertical, si no el IK del servo visual (que desplaza el punto unos mm) cae justo en el borde del alcance
        return _ok_raw(k, tilt) if _ok_raw(k, max(tilt - _extra, 0.0)) is not None else None
    if separate_tilts or src_tilt_deg is not None:
        # cada extremo (origen/destino) busca su propia inclinacion minima: la orientacion se interpola en el transporte
        zdd, tl = {}, {}
        for k in pts:
            candidates = (src_tilt_deg,) if k == "s" and src_tilt_deg is not None else tilts_deg
            for tilt in np.radians(candidates):
                zk = ok_tilt(k, tilt)
                if zk is not None: zdd[k], tl[k] = zk, float(np.degrees(tilt)); break
        if len(zdd) == len(pts):
            chosen = (tl["s"], zdd)
            info.update(tilt_s_deg=tl["s"], tilt_d_deg=tl.get("d"))
    else:
        for tilt in np.radians(tilts_deg):
            zk = {}
            for k in pts:
                zk[k] = ok_tilt(k, tilt)
                if zk[k] is None:
                    break
            if len(zk) == len(pts) and all(v is not None for v in zk.values()):
                chosen = (float(np.degrees(tilt)), zk); break
    if chosen is None:
        raise RuntimeError("Ni agarre ni aproximacion alcanzables con ninguna inclinacion (pieza demasiado alta/cerca de la base?)")
    tilt_deg, zd = chosen
    z_s = z_hs = zd["s"]
    p_s = pts["s"]
    elevacion = np.array([0., 0., h])
    hov_s = p_s + elevacion if vertical_hover else p_s - h * z_s
    info.update(tilt_deg=tilt_deg, z_grasp=z_g, hover_h=h)
    open_c, close_c = g["open_cmd_rad"], g["close_cmd_rad"]
    S = []
    x_s = xcl_k["s"]
    q_hov, inf_h = kin.ik_multi(hov_s, z_hs, x_s, q0=q0, margin=margin)
    if not inf_h["ok"]:
        raise RuntimeError("IK sin solucion en la pose de aproximacion")
    q_start = np.asarray(q0 if q0 is not None else kin.q_ref, float)
    if vertical_hover:                                                 # ACERCAMIENTO COORDINADO: 1) girar el pan (y el roll) ARRIBA con el brazo como esta (pose alta de reposo), 2) extender/bajar al hover dentro del plano radial -> no barre piezas al girar
        if safe_q is not None:                                         # subir primero a una forma ALTA sin girar el pan (no barre piezas)
            q_up = q_start.copy(); q_up[1:4] = safe_q
            S.append(JointSegment(q_start, q_up, max(1.5, float(np.max(np.abs(q_up - q_start))) / 0.8), gripper=open_c, label="subir seguro")); q_start = q_up
        q_mid = q_start.copy(); q_mid[0] = q_hov[0]; q_mid[4] = q_hov[4]
        S.append(JointSegment(q_start, q_mid, max(1.5, float(np.max(np.abs(q_mid - q_start))) / 0.8), gripper=open_c, label="giro alto"))
        S.append(JointSegment(q_mid, q_hov, max(2.0, float(np.max(np.abs(q_hov - q_mid))) / 0.8), label="a hover origen"))
    else: S.append(JointSegment(q_start, q_hov, max(2.0, float(np.max(np.abs(q_hov - q_start))) / 0.8), gripper=open_c, label="a hover origen"))
    if preload > 0:                                                    # PRECARGA de la holgura: bajar `preload` m de mas, subir al punto de agarre y cerrar ahi: asi no hay inversion de sentido al despegar con la pieza
        p_lo = p_s - np.array([0.0, 0.0, preload]); S.append(Segment(hov_s, p_lo, z_hs, z_s, x_s, _dur(hov_s, p_lo, 0.05), label="descenso")); S.append(Segment(p_lo, p_s, z_s, z_s, x_s, 1.2, label="descenso"))
    else: S.append(Segment(hov_s, p_s, z_hs, z_s, x_s, _dur(hov_s, p_s, 0.05), label="descenso"))
    S.append(Segment(p_s, p_s, z_s, z_s, x_s, 0.8, gripper=close_c, label="cerrar"))
    if preload > 0 and vertical_hover:                                 # DESPEGUE LENTO: los primeros 10 mm de subida muy despacio (el lazo cartesiano sigue la recta sin tiron mientras la base aun esta entre las vecinas)
        u_r = p_s[:2] / (np.linalg.norm(p_s[:2]) + 1e-9); p_up = p_s + np.array([u_r[0] * liftoff_out, u_r[1] * liftoff_out, 0.025]); S.append(Segment(p_s, p_up, z_s, z_s, x_s, 1.25, label="ascenso con pieza")); S.append(Segment(p_up, hov_s, z_s, z_hs, x_s, _dur(p_up, hov_s, 0.04), label="ascenso con pieza"))
    else: S.append(Segment(p_s, hov_s, z_s, z_hs, x_s, _dur(p_s, hov_s, 0.06), label="ascenso con pieza"))
    if dst_xy is None:
        return S, info
    p_d, z_d, x_d = pts["d"], zd["d"], xcl_k["d"]
    z_hd = z_d
    hov_d = p_d + elevacion if vertical_hover else p_d - h * z_d
    if via_radius is None: S.append(Segment(hov_s, hov_d, z_hs, z_hd, (x_s, x_d), _dur(hov_s, hov_d, 0.12, 1.0), label="transporte"))
    else:
        arc = ArcSegment(hov_s, hov_d, z_hs, z_hd, (x_s, x_d), 1.0, via_radius=via_radius, label="transporte"); arc.T = max(1.0, arc.length() / 0.12)       # arco por radio >= via_radius (m)
        S.append(arc)
    S.append(Segment(hov_d, p_d, z_hd, z_d, x_d, _dur(hov_d, p_d, 0.05), label="descenso destino"))
    S.append(Segment(p_d, p_d, z_d, z_d, x_d, 0.8, gripper=open_c, label="soltar"))
    S.append(Segment(p_d, hov_d, z_d, z_hd, x_d, _dur(p_d, hov_d, 0.05 if vertical_hover else 0.08), label="retirada"))
    return S, info
