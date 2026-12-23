"""Planifica UN movimiento del juego (origen -> destino, tipo de pieza) con la cinematica calibrada, comprobando choques
contra las piezas que hay. No toca el robot. Corre en el venv del juego."""
import json
import os
from pathlib import Path

import mujoco
import numpy as np

import comun as C
import plan_mirar as PM
import plan_peon as P
import regla_ilc

cal, Tbt = P.cal, P.Tbt
# Medidas de model/robot_workspace/robot_workspace.xml, el modelo del visor del juego (las piezas impresas son esas).
# NO usar scene_chess.xml / pieces_info.json: son otras piezas (mas anchas). Todas: base 21, cuello 13, cuerpo 17 mm.
ALTO = {"pawn": 39.0, "rook": 44.0, "knight": 52.0, "bishop": 54.5, "queen": 55.0, "king": 58.8}
ANCHO = {k: 17.0 for k in ALTO}
BASE = (10.5, 8.0)                            # radio y alto del disco de la base
# pieza: (apertura al bajar, altura de la punta al agarrar, limite de cierre)  mm; apertura segun la formula (la real es +1,6)
# caballo y alfil mas abajo (8-dic): a 36-37 mm las yemas apenas rozaban el borde del collar (24-27 mm de alto, 17 de ancho)
AGARRE = {"pawn": (22.0, 31.0, 13.0), "knight": (22.0, 32.0, 13.0), "rook": (22.0, 35.0, 13.0),
          "bishop": (22.0, 33.0, 13.0), "queen": (22.0, 38.0, 13.0), "king": (22.0, 43.0, 13.0)}
MARGEN = 0.8                                  # holgura minima contra las vecinas (mm)
CACHE = C.AQUI / "columnas.npz"
_LENTO = os.environ.get("SO101_LENTO") == "1"
# s de cada bajada / subida, muestras (10 ms) de la parada para mirar y de la foto, y paradas al agarrar y soltar
T_BAJA1, T_BAJA2, T_SUBE_CON, T_SUBE_VACIO = (0.9, 1.1, 1.8, 1.8) if _LENTO else (0.7, 0.8, 1.2, 0.8)
PARADA_MIRAR, FOTO = (80, 55) if _LENTO else (60, 30)
P_AGARRE, P_SUELTA = (3.1, 2.3) if _LENTO else (1.9, 1.3)
K_CERRAR, K_ABRIR = (100, 150) if _LENTO else (60, 70)
s5 = lambda u: 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


class SinPlan(RuntimeError):
    pass


def raw_pinza(mm_formula):
    return int(round(3917.8 - (mm_formula - 0.8) / 14.4 * 4096 / (2 * np.pi)))


def punto(casilla):
    """(x, y) en el marco del tablero de una casilla ('e5') o de la zona de descarte ('D:L:3')."""
    if casilla.startswith("D:"):
        import chess_board
        _, lado, i = casilla.split(":")
        p = np.array(chess_board.Board(C.cfg, "black").discard_slot("left" if lado.upper() == "L" else "right", int(i))[:2]) * 1000
        return tuple((np.linalg.inv(Tbt) @ [p[0], p[1], Tbt[2, 3], 1])[:2])
    col = 8 - "abcdefgh".index(casilla[0]); fila = 9 - int(casilla[1])          # el robot juega con negras
    return P.casilla(f"{col},{fila}")


def columna(casilla, h, viaje):
    """(alturas crecientes, posturas) de la linea vertical sobre la casilla; se guardan para no recalcular."""
    clave = f"{casilla.replace(':', '_')}_{int(h * 10)}_{int(viaje * 10)}"
    cache = dict(np.load(CACHE)) if CACHE.exists() else {}
    alturas = lambda n: h + (viaje - h) * s5(np.linspace(0, 1, n))
    if clave in cache and pareja(alturas(len(cache[clave])), cache[clave], h, viaje):
        return alturas(len(cache[clave])), cache[clave]
    q = None
    for respaldo in (False, True):             # primero el calculo de siempre; el de respaldo solo si ese no construye nada
        cal.respaldo = respaldo
        try:
            q = P.columna(*punto(casilla), h, viaje, seg=3.0)[0][::-1]
        except AssertionError:
            continue
        finally:
            cal.respaldo = False
        if pareja(alturas(len(q)), q, h, viaje):
            break
        try:
            q = _continua(casilla, alturas(len(q)), q)
        except SinPlan:
            q = None
            continue
        if pareja(alturas(len(q)), q, h, viaje):
            break
        q = None
    if q is None:
        raise SinPlan(f"no hay columna vertical en {casilla}")
    cache[clave] = q
    np.savez(CACHE, **cache)
    return alturas(len(q)), q


SALTO_MAX = np.radians(0.9)                   # entre muestras de 10 ms (90 deg/s)
VEL_BAJADA, ACEL_BAJADA = np.radians(70.0), np.radians(1000.0)      # la de d7 que corto pedia 59 deg/s y 6000 deg/s2


def pareja(alturas, q, h, viaje):
    """¿Las tres bajadas y subidas que se hacen con esta columna salen sin saltos ni quiebros? (una columna normal pide
    unos 20-35 deg/s y 100 deg/s2; la de d7 que provoco el corte, 59 deg/s y 6000 deg/s2)"""
    if np.abs(np.diff(q, axis=0)).max() > SALTO_MAX:
        return False
    mirar = min(h + 26.0, viaje - 15.0)
    for a, b, seg in ((viaje, mirar, T_BAJA1), (mirar, h, T_BAJA2), (h, viaje, T_SUBE_VACIO)):
        t = entre(alturas, q, a, b, seg)
        if np.abs(np.diff(t, axis=0)).max() * 100 > VEL_BAJADA or np.abs(np.diff(t, 2, axis=0)).max() * 1e4 > ACEL_BAJADA:
            return False
    return True


def _continua(casilla, alturas, q):
    """Casi estirado (fila 1) la columna calculada puede saltar de una postura a otra. Se rehace entera de arriba abajo,
    cada postura partiendo de la anterior, probando varias inclinaciones de la pinza (abajo, arriba)."""
    x, y = punto(casilla)
    n = Tbt[:3, 2]
    for abajo, arriba in ((20, 20), (20, 30), (25, 35), (15, 25), (30, 40), (30, 30), (10, 20), (40, 45)):
        nuevo, previo = np.empty_like(q), q[-1]
        for i in range(len(q) - 1, -1, -1):
            p = (Tbt @ np.array([x, y, alturas[i], 1.0]))[:3]
            fuera = np.array([p[0], p[1], 0.0]); fuera -= n * (fuera @ n); fuera /= np.linalg.norm(fuera)
            t = np.radians(abajo + (arriba - abajo) * (alturas[i] - alturas[0]) / (alturas[-1] - alturas[0]))
            previo, err = cal.ik_cercana(p, -n * np.cos(t) + fuera * np.sin(t), np.array([-1.0, 0, 0]), previo)
            nuevo[i] = previo
            if err > 0.5 or (i < len(q) - 1 and np.abs(nuevo[i] - nuevo[i + 1]).max() > SALTO_MAX):
                break
        else:
            return nuevo
    raise SinPlan(f"no hay columna vertical continua en {casilla}")


def entre(alturas, q, a, b, seg):
    hh = a + (b - a) * s5(np.linspace(0, 1, int(seg * 100)))
    return np.array([np.interp(hh, alturas, q[:, j]) for j in range(5)]).T


def dedos(apertura):
    """Puntos de la superficie de las mordazas en ejes de la herramienta respecto a la punta."""
    m, d = C.kin.model, C.kin.data
    g = (apertura + 1.6 - 0.8) / 14.4
    rng = np.random.default_rng(0)
    for n in ("gripper", "jaw_1_slide", "jaw_2_slide"):
        j = m.joint(n); lo, hi = m.jnt_range[j.id]; d.qpos[m.jnt_qposadr[j.id]] = lo + g / 5.5554 * (hi - lo)
    d.qpos[C.kin.qadr] = np.radians([0, 90, -90, 90, 0]); mujoco.mj_forward(m, d)
    s = m.site("tcp").id; p, R = d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()
    pts = []
    for i in range(m.ngeom):
        nombre = m.body(m.geom_bodyid[i]).name            # mordazas y cuerpo de la pinza (con la camara): rigidos con la punta
        if not (nombre.startswith("jaw") or nombre == "gripper") or m.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[i] != 2:
            continue
        k = m.geom_dataid[i]
        V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        F = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        t = rng.choice(len(F), 2500, p=area / area.sum()); r1, r2 = rng.random((2, 2500)); s1 = np.sqrt(r1)
        P_ = a[t] * (1 - s1)[:, None] + b[t] * (s1 * (1 - r2))[:, None] + c[t] * (s1 * r2)[:, None]
        pts.append((np.vstack([P_, V]) @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - p) @ R * 1000)
    return np.vstack(pts)


def muneca():
    """Vertices de la muneca en la postura actual del modelo, en el marco base (mm)."""
    m, d = C.kin.model, C.kin.data
    out = []
    for i in range(m.ngeom):
        if m.body(m.geom_bodyid[i]).name == "wrist" and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[i]
            V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]][::3]
            out.append((V @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]) * 1000)
    return np.vstack(out)


def revisar(q, F, vecinas, colgando=None):
    """Menor holgura (mm) de los dedos (y de la pieza que cuelga) contra las vecinas a lo largo de las posturas q."""
    peor, quien = 1e9, None
    if not vecinas:
        return peor, quien
    centros = {c: punto(c) for c in vecinas}
    inv = np.linalg.inv(Tbt)
    for x in q:
        Tt = inv @ cal.tcp(x)
        p = Tt[:3, 3]
        cerca = [c for c, v in centros.items() if np.hypot(p[0] - v[0], p[1] - v[1]) < 130]
        if not cerca or p[2] > 135:
            continue
        S = np.vstack([F @ Tt[:3, :3].T + p, muneca() @ inv[:3, :3].T + inv[:3, 3]])
        for c in cerca:
            tipo, (vx, vy) = vecinas[c], centros[c]
            r = np.hypot(S[:, 0] - vx, S[:, 1] - vy)
            for radio, alto in ((ANCHO[tipo] / 2, ALTO[tipo]), BASE):
                sel = S[:, 2] < alto + 1.0
                if sel.any() and r[sel].min() - radio < peor:
                    peor, quien = float(r[sel].min() - radio), c
            if colgando:
                mia, h = colgando
                if p[2] - h < ALTO[tipo] + 2.0:                       # la base de la pieza colgada, a la altura de la vecina
                    v = float(np.hypot(p[0] - vx, p[1] - vy) - (ANCHO[mia] + ANCHO[tipo]) / 2)
                    if v < peor:
                        peor, quien = v, c
    return peor, quien


# a 0,95 rad/s el hombro oscilaba al frenar (0,77 deg: el control corto el enroque, 8-dic)
LENTO = os.environ.get("SO101_LENTO") == "1"  # SO101_LENTO=1 vuelve a los tiempos de la partida que se gano
V_VIAJE, RAMPA = (1.6, 0.6) if LENTO else (2.1, 0.5)      # SIN pieza (8-dic: 120 deg/s): rad/s y s de arranque / frenada
V_REVISION, RAMPA_REVISION = 0.65, 0.9        # los choques se revisan sobre el mismo camino con muestras mas juntas
HOLGURA_BRAZO = 8.0                           # mm de margen en ALTURA sobre las piezas en ese trayecto
HOLGURA_LADO = 3.0                            # mm minimos de lado (la bajada junto a las vecinas usa 0,8)
_nube = []


def salida_park():
    """La parte de la ruta ensenada que solo SUBE desde PARK (sin girar la base): (posturas, raw de PARK)."""
    import ruta as RT
    S = np.asarray(RT.preparar("park_play_alto", 1.8)[0], float)
    n = int(np.argmax(np.abs(S[:, 0] - S[0, 0]) > 40))
    return np.array([C.q_de_raw(r) for r in S[:n]]), [int(round(v)) for v in S[0]]


def temporizar(camino, v=V_VIAJE, tr=RAMPA):
    """Recorre las posturas a velocidad de junta <= v, con arranque y frenada suaves, a 100 Hz.
    El avance se mide con la distancia normal entre posturas: medido con "la junta que mas se mueve" las demas
    daban un tiron cada vez que cambiaba la junta dominante (1000 deg/s2)."""
    camino = camino[np.r_[True, np.linalg.norm(np.diff(camino, axis=0), axis=1) > 1e-6]]
    d_ = np.diff(camino, axis=0)
    largo = np.linalg.norm(d_, axis=1)
    s = np.r_[0.0, np.cumsum(largo)]
    v = min(v / float((np.abs(d_).max(1) / largo).max()), s[-1] / tr)       # la junta mas rapida no pasa de v
    T = s[-1] / v + tr
    t = np.arange(1, int(round(T * 100)) + 1) / 100
    vel = s5(np.clip(np.minimum(t, T - t) / tr, 0, 1))
    d = np.cumsum(vel); d *= s[-1] / d[-1]
    return np.array([np.interp(d, s, camino[:, j]) for j in range(5)]).T


def desde_park(destino, giro_fin=0.75, estira_ini=0.3):
    """Camino continuo PARK -> postura 'destino' sin pasar por PLAY: sube, gira recogido y se estira al final."""
    sube, _ = salida_park()
    w = sube[-1]
    u = np.linspace(0, 1, 300)[1:]
    # la base termina de girar antes de estirarse: se entra a la casilla desde el lado de la base, donde no hay piezas
    pronto, tarde = s5(np.clip(u / giro_fin, 0, 1)), s5(np.clip((u - estira_ini) / (1 - estira_ini), 0, 1))
    peso = np.c_[pronto, tarde, tarde, tarde, pronto]
    camino = np.vstack([sube, w + peso * (destino - w)])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(camino, axis=0), axis=1))]
    fino = np.linspace(0, s[-1], 600)
    camino = np.array([np.interp(fino, s, camino[:, j]) for j in range(5)]).T
    k = 121                                                                  # redondear la esquina sin mover los extremos
    ancho = np.vstack([2 * camino[0] - camino[k // 2:0:-1], camino, 2 * camino[-1] - camino[-2:-k // 2 - 1:-1]])
    return np.array([np.convolve(ancho[:, j], np.ones(k) / k, "valid") for j in range(5)]).T


def brazo_libre(q, piezas):
    """Menor holgura (mm) de todo el brazo movil contra las piezas a lo largo de las posturas q."""
    m, d = C.kin.model, C.kin.data
    if not _nube:
        for g in range(m.ngeom):
            i = m.geom_dataid[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and i >= 0 and m.geom_bodyid[g] > 2:
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                _nube.append((g, v[:: max(1, len(v) // 400)]))
    inv = np.linalg.inv(Tbt)
    centros = {c: (punto(c), t) for c, t in piezas.items()}
    peor, quien = 1e9, None
    g = (AGARRE["pawn"][0] + 1.6 - 0.8) / 14.4                  # mordazas con la apertura con la que viaja
    pinza = [m.body(m.geom_bodyid[i]).name.startswith(("jaw", "gripper")) for i, _ in _nube]
    for x in np.vstack([q[::4], q[-1:]]):
        real = cal.tcp(x)[:3, 3]
        for nombre in ("gripper", "jaw_1_slide", "jaw_2_slide"):
            j = m.joint(nombre); lo, hi = m.jnt_range[j.id]; d.qpos[m.jnt_qposadr[j.id]] = lo + g / 5.5554 * (hi - lo)
        d.qpos[C.kin.qadr] = x; mujoco.mj_forward(m, d)
        # la pinza del modelo de fabrica queda hasta 14 mm por debajo de la medida en la calibracion: se coloca donde esta
        delta = real - d.site_xpos[m.site("tcp").id] * 1000
        S = np.vstack([(v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]) * 1000 + (delta if es else 0.0) for (i, v), es in zip(_nube, pinza)])
        S = S @ inv[:3, :3].T + inv[:3, 3]
        S = S[S[:, 2] < max(ALTO.values()) + HOLGURA_BRAZO]
        for c, ((vx, vy), t) in centros.items():
            sel = S[S[:, 2] < ALTO[t] + HOLGURA_BRAZO]
            if len(sel):
                v = float(np.hypot(sel[:, 0] - vx, sel[:, 1] - vy).min() - BASE[0])
                if v < peor:
                    peor, quien = v, c
    return peor, quien


CARGA_HOMBRO = 0.21                           # Nm: por debajo el hombro queda suelto y oscila solo


def carga_hombro(q):
    m, d = C.kin.model, C.kin.data
    d.qpos[C.kin.qadr] = q; d.qvel[:] = 0; d.qacc[:] = 0
    mujoco.mj_forward(m, d)
    return abs(float(d.qfrc_bias[m.jnt_dofadr[m.joint("shoulder_lift").id]]))


def columna_cargada(casilla, bajo, viaje):
    """La columna con la mayor altura de viaje (<= viaje) en la que el hombro no se queda sin carga. Cerca de la base
    (d8, e8) para subir alto el brazo se echa hacia atras: ahi el hombro oscilaba y el control cortaba (8-dic).
    -> (altura de viaje, alturas, posturas)"""
    hubo = False
    for v in [viaje] + [x for x in (101.0, 95.0, 90.0, 85.0, 80.0) if x < viaje]:
        try:
            alt, col = columna(casilla, bajo, v)
        except SinPlan:
            continue
        hubo = True
        if min(carga_hombro(q) for q in np.vstack([col[::10], col[-1:]])) >= CARGA_HOMBRO:
            return v, alt, col
    if casilla.startswith("D:"):                       # el descarte del fondo no tiene altura mejor: como siempre
        return (viaje, *columna(casilla, bajo, viaje))
    raise SinPlan(f"sobre {casilla} el hombro quedaria sin carga a cualquier altura" if hubo else f"el brazo no alcanza {casilla} con esta pieza")


def viaje_libre(q, piezas, objetivo):
    """brazo_libre para un trayecto que empieza o acaba encima de 'objetivo': esa pieza solo cuenta mientras la punta
    esta apartada de su vertical (justo encima, los dedos la rodean y eso lo revisa la columna)."""
    peor, quien = brazo_libre(q, {c: t for c, t in piezas.items() if c != objetivo})
    if objetivo in piezas:
        x, y = punto(objetivo)
        inv = np.linalg.inv(Tbt)
        lejos = np.array([np.hypot(*((inv @ cal.tcp(z))[:2, 3] - (x, y))) > 15.0 for z in q])
        if lejos.any():
            v, c = brazo_libre(q[lejos], {objetivo: piezas[objetivo]})
            if v < peor:
                peor, quien = v, c
    return peor, quien


# vibracion que corta el movimiento (grados): holgada solo si la punta, y lo que cuelgue de ella, pasa sobre el rey
VIB_ALTO, VIB_CERCA = 1.0, 0.5
SOBRE_PIEZAS = max(ALTO.values()) + 7.0       # mm sobre el tablero que debe librar lo mas bajo que va en la pinza
BAJO_PUNTA = 10.0                             # las yemas llegan unos mm por debajo de la punta


def limite_vibracion(q, cuelga=None):
    """cuelga = (muestra inicial, muestra final, mm de pieza bajo la punta). -> limite por muestra, en radianes."""
    inv = np.linalg.inv(Tbt)
    i = np.r_[np.arange(0, len(q), 5), len(q) - 1]
    z = np.interp(np.arange(len(q)), i, [(inv @ cal.tcp(q[k]))[2, 3] for k in i])
    baja = np.full(len(q), BAJO_PUNTA)
    if cuelga:
        baja[cuelga[0]:cuelga[1]] = cuelga[2]
    return np.radians(np.where(z - baja > SOBRE_PIEZAS, VIB_ALTO, VIB_CERCA))


def recto(q0, q1, v=V_REVISION, rampa=RAMPA_REVISION):
    """Linea recta en juntas, con el mismo arranque y frenada suaves que el viaje desde PARK."""
    return temporizar(q0 + np.linspace(0, 1, 200)[:, None] * (q1 - q0), v, rampa)


def enlace(q0, q1, piezas, objetivo):
    """De encima de la casilla anterior a encima de la siguiente pieza, sin pieza. Directo si libra todo; si no, pasando
    por PLAY sin detenerse. -> (trayectoria, la misma despacio para revisar choques)"""
    inv = np.linalg.inv(Tbt)
    alto = lambda x: (inv @ cal.tcp(x))[2, 3]
    despacio = recto(q0, q1)
    holgura, _ = viaje_libre(despacio, piezas, objetivo)
    if holgura >= HOLGURA_LADO and min(alto(x) for x in despacio[::10]) >= min(alto(q0), alto(q1)) - 5.0:
        return recto(q0, q1, V_VIAJE, RAMPA), despacio
    medio = C.q_de_raw(P.PLAY)
    return (np.vstack([recto(q0, medio, V_VIAJE, RAMPA), recto(medio, q1, V_VIAJE, RAMPA)]),
            np.vstack([recto(q0, medio), recto(medio, q1)]))


V_CARGA, RAMPA_CARGA = (1.0, 0.8) if LENTO else (1.3, 0.7)      # llevando la pieza comida hasta home


def a_la_caja(previo, pieza, h, F, vecinas, origen):
    """De encima de la casilla (pieza ya levantada) a home. Directo; si la pieza colgada rozaria alguna, pasando por PLAY."""
    play = C.q_de_raw(P.PLAY)
    directo = [desde_park(previo)[::-1]]
    por_play = [np.linspace(previo, play, 200), desde_park(play)[::-1]]
    for caminos in (directo, por_play):
        lleva = np.vstack([temporizar(c, V_CARGA, RAMPA_CARGA) for c in caminos])
        despacio = np.vstack([temporizar(c, V_REVISION, RAMPA_REVISION) for c in caminos])
        brazo, quien1 = viaje_libre(despacio, vecinas, origen)
        colgando, quien2 = revisar(despacio[::8], F, vecinas, (pieza, h))
        if brazo >= HOLGURA_LADO and colgando >= MARGEN:
            return lleva, min(brazo, colgando)
    raise SinPlan(f"llevando la pieza de {origen} a home rozaria la de {quien2 if colgando < MARGEN else quien1}")


def planificar(origen, destino, pieza, color, piezas, desde="play", hasta="play", descartadas=(), caja=False):
    """piezas: {casilla: tipo} de lo que hay en el tablero ANTES del movimiento. desde: "park", "play" o la postura donde
    quedo el brazo (encima de la casilla anterior). hasta: "park", "play" o "arriba" (quedarse encima del destino).
    descartadas: casillas de descarte ya ocupadas. -> dict para mover_run.py"""
    apertura, h, cierre = AGARRE[pieza]
    viaje = min(112.0, h + 70.0)
    vecinas = {c: t for c, t in piezas.items() if c not in (origen, destino)}
    F = dedos(apertura)
    sube, park_raw = salida_park()
    libre = not isinstance(desde, str)
    if libre:
        inicio, inicio_raw, desde = np.asarray(desde, float), C.raw_de_q(desde), "libre"
    else:
        inicio, inicio_raw = (sube[0], park_raw) if desde == "park" else (C.q_de_raw(P.PLAY), P.PLAY)
    vacios = []                                   # tramos de viaje con la pinza vacia: (muestra inicial, final)
    q, ev, previo = [inicio[None]], [], inicio
    ev.append(dict(tipo="preparar_pinza", casilla=origen, k=5, raw=raw_pinza(apertura)))     # se abre mientras viaja
    largo = lambda: sum(len(t) for t in q)
    holguras = []
    caja = caja and destino.startswith("D:")
    pasos = ((origen, h, "cerrar", P_AGARRE),) if caja else ((origen, h, "cerrar", P_AGARRE), (destino, h + 1.0, "abrir", P_SUELTA))
    for casilla, bajo, accion, pausa in pasos:
        alto_v, alt, col = columna_cargada(casilla, bajo, viaje)
        mirar_h = min(bajo + 26.0, alto_v - 15.0)
        a, b = entre(alt, col, alto_v, mirar_h, T_BAJA1), entre(alt, col, mirar_h, bajo, T_BAJA2)
        c = entre(alt, col, bajo, alto_v, T_SUBE_CON if accion == "cerrar" else T_SUBE_VACIO)
        if accion == "cerrar" and desde == "park":
            camino = desde_park(a[0])
            tr, tr_revisar = temporizar(camino), temporizar(camino, V_REVISION, RAMPA_REVISION)
            v, quien = viaje_libre(tr_revisar, piezas, casilla)
            if v < HOLGURA_LADO:
                raise SinPlan(f"al salir de PARK hacia {casilla} paso a {v:.1f} mm de la pieza de {quien}")
        elif accion == "cerrar" and libre:             # de la captura directo a la pieza siguiente
            tr, tr_revisar = enlace(previo, a[0], {**piezas, **{c: "king" for c in descartadas}}, casilla)
        elif accion == "cerrar":                       # desde PLAY: tambien va sin pieza
            tr, tr_revisar = P.tramo(previo, a[0], V_VIAJE), P.tramo(previo, a[0])
        else:                                          # con la pieza: como siempre
            tr = tr_revisar = P.tramo(previo, a[0])
        colg = (pieza, h) if accion == "abrir" else None
        for tramo_, cuelga, nombre in ((tr_revisar, colg, "el viaje"), (a, colg, "la bajada"), (b, colg, "la bajada final"), (c, (pieza, h) if accion == "cerrar" else None, "la subida")):
            v, quien = revisar(tramo_[::8], F, vecinas, cuelga)
            holguras.append(v)
            if v < MARGEN:
                raise SinPlan(f"en {nombre} sobre {casilla} paso a {v:.1f} mm de la pieza de {quien}")
        if accion == "cerrar":
            vacios.append((largo(), largo() + len(tr)))
        q.append(tr); q.append(a)
        k_foto = largo() + FOTO                # la vision tarda 0,05 s
        q.append(np.repeat(a[-1:], PARADA_MIRAR, 0))
        mirar = dict(tipo="mirar", casilla=casilla, xy=[float(v) for v in punto(casilla)], descarte=casilla.startswith("D:"),
                     peon=accion == "cerrar" and not casilla.startswith("D:"),          # buscar la pieza (cualquiera) con la red
                     foto=k_foto, aplicar=largo(), jinv=PM.jinv(b[-1]).tolist())
        q.append(b); ev.append(mirar)
        # medido en 79 paradas de la partida ganada: al llegar abajo el brazo ya esta asentado (1,3 mm constante) y la
        # correccion en reposo, adelantada en mover_run, termina antes de 0,6 s
        if accion == "cerrar":                 # acercar rapido hasta 1,3 mm por lado y apretar suave solo el final
            ev.append(dict(tipo="cerrar", casilla=casilla, k=largo() + K_CERRAR, raw=raw_pinza(18.0)))
            ev.append(dict(tipo="apretar", casilla=casilla, k=largo() + K_CERRAR + 50, raw=raw_pinza(cierre)))
        else:
            ev.append(dict(tipo="abrir", casilla=casilla, k=largo() + K_ABRIR, raw=raw_pinza(apertura)))
        q.append(np.repeat(b[-1:], int(pausa * 100), 0)); q.append(c)
        mirar["fin"] = largo()
        previo = c[-1]
    if caja:
        lleva, holgura = a_la_caja(previo, pieza, h, F, vecinas, origen)
        holguras.append(holgura)
        q.append(lleva)
        ev.append(dict(tipo="abrir", casilla=destino, k=largo() + 40, raw=raw_pinza(apertura)))     # soltar sobre la caja
        q.append(np.repeat(lleva[-1:], 100, 0))
        vuelta, hasta = lleva[-1:], "park"
    elif hasta == "park":
        camino = desde_park(previo)[::-1]
        vuelta = temporizar(camino)
        despues = {c: t for c, t in piezas.items() if c != origen}
        if not destino.startswith("D:"):
            despues[destino] = pieza
        v, quien = viaje_libre(temporizar(camino, V_REVISION, RAMPA_REVISION), despues, destino)
        if v < HOLGURA_LADO:
            raise SinPlan(f"al volver a PARK desde {destino} paso a {v:.1f} mm de la pieza de {quien}")
    elif hasta == "play":
        vuelta = P.tramo(previo, C.q_de_raw(P.PLAY), V_VIAJE)
    else:                                          # "arriba": el siguiente paso sale desde aqui
        vuelta = previo[None]
    if hasta != "arriba" and not caja:
        vacios.append((largo(), largo() + len(vuelta)))
    q.append(vuelta); q.append(np.repeat(vuelta[-1:], 40, 0))
    q = np.vstack(q)
    vel = np.degrees(np.abs(np.diff(q, axis=0)).max()) * 100
    giro = np.degrees(np.abs(q[:, 4]).max())
    if vel > 125 or giro > 60:
        raise SinPlan(f"velocidad {vel:.0f} deg/s o giro de muneca {giro:.0f} deg fuera de limite")
    k_con, k_sin = (next(e["k"] for e in ev if e["tipo"] == t) for t in ("cerrar", "abrir"))
    # regla aprendida en el robot, solo en los viajes sin pieza. Para apagarla: SO101_SIN_REGLA=1 ./jugar.sh ...
    corr = np.zeros_like(q) if os.environ.get("SO101_SIN_REGLA") == "1" else regla_ilc.correccion(q, vacios)
    return dict(q=q, corr=corr, lim_vib=limite_vibracion(q, (k_con, k_sin, h)), eventos=ev, R_tablero=Tbt[:3, :3], play_raw=inicio_raw,
                fin_raw=park_raw if hasta == "park" else P.PLAY if hasta == "play" else C.raw_de_q(previo), suelta=hasta == "park", apertura=apertura, cierre_raw=raw_pinza(cierre), holgura=min(holguras))
