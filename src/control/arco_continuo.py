"""Traslado continuo y validación geométrica del conjunto garra y pieza en MuJoCo."""
import mujoco
import numpy as np

from controller import Segment, min_jerk
from orientacion_radial import transportar_orientacion
from so101_kin import HERE, rot_align

ARCO = "arco continuo"
HOLGURA = 0.003
SUELTA = 0.0005
RADIO_BASE = 0.013


class AgarreSinHolgura(RuntimeError):
    """El inicio del arco es independiente de su altura y duración."""


class ArcoContinuo:
    """Subida y bajada verticales unidas por un desplazamiento sin parada."""

    sampled = True  # La duración ya se expresa en segundos de ejecución.
    gripper = None
    label = ARCO

    def __init__(self, agarre, suelta, altura, duracion):
        self.p0, self.p1 = agarre.p1.copy(), suelta.p0.copy()
        self.z0, self.z1 = agarre.z1, suelta.z0
        x_origen, x_destino = agarre.x_des, suelta.x_des
        if x_origen @ x_destino < 0:
            x_destino = -x_destino  # Los dedos admiten cualquiera de los dos signos del eje de cierre.
        self.x_des = x_origen, x_destino
        self.altura, self.T = altura, duracion

    def sample(self, t):
        u = np.clip(t / self.T, 0.0, 1.0)
        s, ds = min_jerk((u - 0.26) / 0.48)
        p = self.p0 + s * (self.p1 - self.p0)
        v = ds / (0.48 * self.T) * (self.p1 - self.p0)
        if u < 0.40:
            h, dh = min_jerk(u / 0.40)
            p[2] = self.p0[2] + h * (self.altura - self.p0[2])
            v[2] = dh * (self.altura - self.p0[2]) / (0.40 * self.T)
        else:
            h, dh = min_jerk((u - 0.60) / 0.40)
            p[2] = self.altura + h * (self.p1[2] - self.altura)
            v[2] = dh * (self.p1[2] - self.altura) / (0.40 * self.T)
        z = (1 - s) * self.z0 + s * self.z1
        x = (1 - s) * self.x_des[0] + s * self.x_des[1]
        R = rot_align(z, x)
        return p, v, R[:, 2], R[:, 0]


class TramoConPieza(Segment):
    sampled = True
    requiere_asentamiento = True


class TrasladoRadial(TramoConPieza):
    """Interpola la orientación respecto al giro de la base en cada XY."""

    def __init__(self, p0, p1, z0, z1, x_des, T, *, label):
        super().__init__(p0, p1, z0, z1, x_des, T, label=label)
        self.origen = rot_align(z0, x_des[0])
        self.destino = transportar_orientacion(p1, p0, rot_align(z1, x_des[1]))

    def sample(self, t):
        s, ds = min_jerk(t / self.T)
        delta = self.p1 - self.p0
        p = self.p0 + s * delta
        ejes = (1 - s) * self.origen + s * self.destino
        R = transportar_orientacion(self.p0, p, rot_align(ejes[:, 2], ejes[:, 0]))
        return p, ds * delta / self.T, R[:, 2], R[:, 0]


def traslado_por_fases(agarre, suelta, altura, *, radial=False):
    origen_alto = np.r_[agarre.p1[:2], altura]
    destino_alto = np.r_[suelta.p0[:2], altura]
    x0, x1 = agarre.x_des, suelta.x_des
    x_comparable = (
        transportar_orientacion(destino_alto, origen_alto, rot_align(suelta.z0, x1))[:, 0]
        if radial else x1
    )
    if x0 @ x_comparable < 0:
        x1 = -x1

    def tramo(p0, p1, z0, z1, eje, etiqueta, tipo=TramoConPieza):
        duracion = max(.5, 1.875 * np.linalg.norm(p1 - p0) / .048)
        return tipo(p0, p1, z0, z1, eje, duracion, label=etiqueta)

    return [
        tramo(agarre.p1, origen_alto, agarre.z1, agarre.z1, x0, "ascenso con pieza"),
        tramo(origen_alto, destino_alto, agarre.z1, suelta.z0, (x0, x1), "transporte",
              TrasladoRadial if radial else TramoConPieza),
        tramo(destino_alto, suelta.p0, suelta.z0, suelta.z0, x1, "descenso destino"),
    ]


def referenciar_pieza(p_agarre, R_agarre, top_z, alto):
    """Expresa el centro de la pieza en el marco del TCP asumiendo que parte vertical."""
    altura_centro = top_z + alto / 2
    return R_agarre.T @ [0.0, 0.0, altura_centro - p_agarre[2]]


def geometria_pieza(p, R, centro_local, R_agarre, top_z, alto):
    """Centro, orientación y altura libre de la base sobre el tablero."""
    centro = p + R @ centro_local
    orientacion = R @ R_agarre.T
    eje_z = orientacion[2, 2]
    semialtura = alto / 2 * abs(eje_z) + RADIO_BASE * np.sqrt(max(0.0, 1 - eje_z**2))
    return centro, orientacion, centro[2] - semialtura - top_z


def punto_suelta_geometrico(suelta_p0, destino_xy, R_agarre, R_suelta, p_agarre, top_z, alto, altura_suelta=SUELTA):
    """Calcula el TCP de suelta para que la base quede sobre destino_xy a `altura_suelta`."""
    centro_local = referenciar_pieza(p_agarre, R_agarre, top_z, alto)
    corregido = suelta_p0.copy()
    corregido[:2] = destino_xy
    centro, _, base = geometria_pieza(corregido, R_suelta, centro_local, R_agarre, top_z, alto)
    corregido[:2] += destino_xy - centro[:2]
    corregido[2] += altura_suelta - base
    return corregido


class HolguraArco:
    """Obstáculos conservadores con la envolvente de las piezas actuales."""

    def __init__(self, kin, cfg, board, ocupacion, piezas, alto, apertura, apertura_suelta):
        spec = mujoco.MjSpec.from_file(str(HERE / cfg["model"]["robot_xml"]))
        for casilla, pieza in ocupacion.items():
            pos = board.square_center(casilla)
            mitad = piezas[pieza]["height_m"] / 2
            pos[2] += mitad
            spec.worldbody.add_geom(name=f"obst_{casilla}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    size=[RADIO_BASE, mitad, 0], pos=pos, contype=0, conaffinity=0)
        cuerpo = spec.worldbody.add_body(name="pieza_transportada", mocap=True)
        cuerpo.add_geom(name="pieza_transportada", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        size=[RADIO_BASE, alto / 2, 0], contype=0, conaffinity=0)
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.robot = np.flatnonzero(self.m.geom_group == 3)
        self.obstaculos = {casilla: self.m.geom(f"obst_{casilla}").id for casilla in ocupacion}
        self.carga = self.m.geom("pieza_transportada").id
        self.mocap = self.m.body_mocapid[self.m.body("pieza_transportada").id]
        self.kin, self.board, self.alto = kin, board, alto
        self.apertura, self.apertura_suelta = apertura, apertura_suelta
        self.q_gripper, self.q_dedo_1, self.q_dedo_2 = [
            self.m.jnt_qposadr[self.m.joint(n).id] for n in ("gripper", "jaw_1_slide", "jaw_2_slide")
        ]
        self.gmax = self.m.joint("gripper").range[1]

    def referenciar(self, agarre, R):
        self.centro_local = referenciar_pieza(agarre.p1, R, self.board.top_z, self.alto)
        self.R_agarre = R

    def geometria_pieza(self, p, R):
        return geometria_pieza(p, R, self.centro_local, self.R_agarre, self.board.top_z, self.alto)

    def punto_suelta(self, suelta, destino_xy, R, altura_suelta=SUELTA):
        corregido = suelta.p0.copy()
        corregido[:2] = destino_xy
        centro, _, base = self.geometria_pieza(corregido, R)
        corregido[:2] += destino_xy - centro[:2]
        corregido[2] += altura_suelta - base
        return corregido

    def revisar(self, q, fase):
        lleva_pieza = fase in (ARCO, "soltar")
        base = None
        if lleva_pieza:
            centro, R, base = self.geometria_pieza(*self.kin.fk(q))
            self.d.mocap_pos[self.mocap] = centro
            mujoco.mju_mat2Quat(self.d.mocap_quat[self.mocap], R.ravel())
        if not self.obstaculos:
            return None, None, base
        g = self.apertura_suelta if fase in ("soltar", "retirada") else self.apertura
        # Durante el traslado también se comprueba la envolvente de las mordazas abiertas.
        self.d.qpos[self.kin.qadr] = q
        self.d.qpos[self.q_gripper] = g
        self.d.qpos[[self.q_dedo_1, self.q_dedo_2]] = 0.04 + 0.0072 * (g - self.gmax)
        mujoco.mj_kinematics(self.m, self.d)
        geoms = [*self.robot, self.carga] if lleva_pieza else self.robot
        dist, cerca = 0.10, None
        for casilla, i in self.obstaculos.items():
            for j in geoms:
                radio = self.m.geom_rbound[i] + self.m.geom_rbound[j] + max(0.0, dist)
                delta = self.d.geom_xpos[i] - self.d.geom_xpos[j]
                if delta @ delta >= radio**2:
                    continue
                d = mujoco.mj_geomDistance(self.m, self.d, int(j), i, max(0.0, dist), None)
                if d < dist:
                    dist, cerca = d, casilla
        return dist, cerca, base


def _ik_alcanzable(kin, arco, q_inicio):
    """Comprueba únicamente que la curva del arco esté dentro del alcance IK del brazo."""
    q = q_inicio.copy()
    for t in np.linspace(0, arco.T, 13):
        p, _, z, x = arco.sample(t)
        q, info = kin.ik(p, z, x, q0=q, max_iters=35, margin=0.02)
        if info["pos_err_m"] > 0.002 or abs(q[4]) > 1.25:
            return False
    return True


def _traslado_alcanzable(kin, tramos, q_inicio):
    q = q_inicio.copy()
    for tramo in tramos:
        for t in np.linspace(0., tramo.T, 15):
            p, _, z, x = tramo.sample(t)
            q, medida = kin.ik(p, z, x, q0=q, max_iters=40, margin=.03)
            if medida["pos_err_m"] > .0015 or medida["ang_err_rad"] > .035 or abs(q[4]) > 1.2:
                return False
    return True


def con_arco(segmentos, kin, holgura, destino_xy, q_seed, qd_max, ritmo=1.0, q_agarre=None, altura_suelta=SUELTA,
             alto=None, top_z=None, *, por_fases=False):
    """Sustituye el traslado del plan por el arco continuo (sin MuJoCo ni verificación si `holgura` es None)."""
    i = next(i for i, s in enumerate(segmentos) if s.label == "cerrar")
    j = next(j for j, s in enumerate(segmentos) if s.label == "soltar")
    agarre, suelta, retirada = segmentos[i], segmentos[j], segmentos[j + 1]
    if q_agarre is None:
        q, _ = kin.ik_multi(agarre.p1, agarre.z1, agarre.x_des, q0=q_seed, margin=0.04)
    else:
        q = q_agarre
    _, R_agarre = kin.fk(q)
    # Los dos sentidos del eje de cierre son válidos. La pieza sigue la orientación
    # del TCP que se alcanza desde el agarre, incluidos esos posibles 180 grados.
    q_dst, _ = kin.ik_multi([*destino_xy, suelta.p0[2]], suelta.z0, suelta.x_des, q0=q, margin=0.04)
    _, R_suelta = kin.fk(q_dst)
    if holgura is None:
        if alto is None or top_z is None:
            raise ValueError("sin holgura se requiere alto y top_z para calcular la suelta")
        punto = punto_suelta_geometrico(suelta.p0, destino_xy, R_agarre, R_suelta, agarre.p1, top_z, alto, altura_suelta)
    else:
        holgura.referenciar(agarre, R_agarre)
        punto = holgura.punto_suelta(suelta, destino_xy, R_suelta, altura_suelta)
    suelta.p0 = suelta.p1 = retirada.p0 = punto
    retirada.p1 = np.array([*punto[:2], retirada.p1[2]])
    altura_extremos = max(agarre.p1[2], suelta.p0[2])
    distancia_xy = np.linalg.norm(suelta.p0[:2] - agarre.p1[:2])
    if por_fases:
        for radial in (False, True):
            for elevacion in (.058, .046, .034):
                altura = altura_extremos + elevacion
                tramos = traslado_por_fases(agarre, suelta, altura, radial=radial)
                if _traslado_alcanzable(kin, tramos, q):
                    modo = " con orientación radial" if radial else ""
                    print(f"TRASLADO: ascenso, giro y avance{modo} a Z {altura*1000:.1f} mm, descenso vertical", flush=True)
                    return [*segmentos[:i + 1], *tramos, suelta, retirada]
        raise RuntimeError("No hay trayectoria alcanzable para el traslado por fases")
    if holgura is None:
        arco_elegido = None
        for elevacion in (0.058, 0.046, 0.034):
            altura = altura_extremos + elevacion
            subida = altura - min(agarre.p1[2], suelta.p0[2])
            T = max(5.0, 1.875 * subida / (0.4 * 0.048), 1.875 * distancia_xy / (0.48 * 0.048))
            duracion = T / max(1.0, ritmo)
            cand = ArcoContinuo(agarre, suelta, altura, duracion)
            arco_elegido = cand
            if _ik_alcanzable(kin, cand, q):
                break
        print(f"ARCO: {arco_elegido.T:.1f} s | pico TCP {arco_elegido.altura * 1000:.1f} mm | sin verificación MuJoCo")
        return [*segmentos[:i + 1], arco_elegido, suelta, retirada]
    motivo = None
    for elevacion in (0.034, 0.046, 0.058, 0.070, 0.082, 0.094, 0.106):
        altura = altura_extremos + elevacion
        subida = altura - min(agarre.p1[2], suelta.p0[2])
        T = max(5.0, 1.875 * subida / (0.4 * 0.048), 1.875 * distancia_xy / (0.48 * 0.048))
        muestras = int(np.ceil(T / 0.05)) + 1
        if ritmo > 1.4:
            duraciones = (T / ritmo, T / 1.4, T)
        else:
            duraciones = (T / ritmo, T) if ritmo > 1.0 else (T,)
        for duracion in duraciones:
            arco = ArcoContinuo(agarre, suelta, altura, duracion)
            try:
                peor, base = comprobar_referencia(kin, arco, q, holgura, qd_max, muestras, altura_suelta + 0.0005)
            except AgarreSinHolgura as exc:
                raise RuntimeError(f"sin arco válido desde agarre hasta suelta: {exc}") from exc
            except RuntimeError as exc:
                motivo = exc
                continue
            print(f"ARCO: {arco.T:.1f} s | pico TCP {altura * 1000:.1f} mm | suelta simulada {base * 1000:.2f} mm")
            if peor:
                print(f"ARCO: holgura mínima {peor[0] * 1000:.1f} mm frente a {peor[1]}")
            return [*segmentos[:i + 1], arco, suelta, retirada]
    raise RuntimeError(f"sin arco válido desde agarre hasta suelta: {motivo}")


def comprobar_referencia(kin, arco, q, holgura, qd_max, muestras, suelta_max=0.001):
    """Comprueba IK y holgura antes de aceptar una altura candidata."""
    dt = arco.T / (muestras - 1)
    q_ini = q.copy()
    peor = None
    for t in np.linspace(0, arco.T, muestras):
        p, _, z, x = arco.sample(t)
        q, info = kin.ik(p, z, x, q0=q, max_iters=40, margin=0.04)
        if info["pos_err_m"] > 0.0015 or abs(q[4]) > 1.2:
            raise RuntimeError("el arco supera el alcance articular")
        if t and np.max(np.abs(q - q_ini)) > qd_max * dt:
            raise RuntimeError("el arco supera la velocidad articular")
        q_ini = q
        dist, cerca, base = holgura.revisar(q, ARCO)
        if dist is not None:
            peor = (dist, cerca) if peor is None or dist < peor[0] else peor
            if dist < HOLGURA:
                motivo = f"holgura insuficiente en {cerca} ({dist * 1000:.1f} mm)"
                if t == 0:
                    raise AgarreSinHolgura(f"{motivo} al iniciar el traslado")
                raise RuntimeError(f"{motivo} a los {t:.2f} s del traslado")
        if base < -0.001:
            raise RuntimeError(f"la pieza cruza el tablero ({base * 1000:.1f} mm)")
    if not 0.0 <= base <= suelta_max:
        raise RuntimeError(f"la suelta queda a {base * 1000:.2f} mm del tablero")
    return peor, base
