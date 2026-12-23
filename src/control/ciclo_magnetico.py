#!/usr/bin/env python3
"""Ciclo de banco PARK → d5 → d4 → PARK para un peón negro en tablero imantado."""
import sys
import argparse
from base64 import b64encode
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
import io
import json
import multiprocessing
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
import subprocess
from time import monotonic, sleep
from urllib.request import urlopen

import numpy as np
from scservo_sdk import GroupSyncWrite

from arco_continuo import ARCO, HOLGURA, HolguraArco, con_arco
from calibrate_zero_readonly import Contact
from chess_board import Board
from controller import Segment, JointSegment
from mirror_raw_readonly import ARM, CAL, IDS, to_model
from pick_place_real import g_to_raw, PIECE_W, GRIP_TQ_CLOSE, PRELOAD
from random_squares import Driver, q_to_raw
from ruta import CUENTAS_RAD, RUTA, estado_brazo, forma, retemporizar
from so101_kin import HERE, SO101Kin, load_config
from tasks import plan_pick_place


ROOT = HERE.parent
URL_MUNECA = "http://127.0.0.1:8766/wrist_raw.jpg"
# PERFIL DE VELOCIDAD. SO101_VEL_ESCALA (0.2-1.0) lo escala todo. 1.0 = perfil de ~5 s (3.2 rad/s de pico y ~38 rad/s^2 ordenados en las esquinas de la ruta: cerca del limite de los servos);
# 0.5 = primera prueba, a ritmo similar al anterior. POR DEFECTO 0.5: sube de forma escalonada (0.5 -> 0.7 -> 1.0) mirando "seguimiento_max_cuentas" y sin que salte la guarda de corriente.
# Uso:  SO101_VEL_ESCALA=0.7 ./jugar.sh --turno_rapido --centrado_rapido
ESCALA = min(max(float(os.environ.get("SO101_VEL_ESCALA", "0.5")), 0.2), 1.0)
HZ = 50                                     # ordenes al bus por segundo (antes 40)
V_TRANSITO = 3.2 * ESCALA                   # rad/s PICO en PARK<->hover (antes 1.5 con perfil de minimo jerk)
A_TRANSITO = 14.0 * ESCALA                  # rad/s^2: perfil trapezoidal (tiempo = L/v + v/a, frente a 1.875*L/v del minimo jerk)
VEL_SOBRE_TABLERO = 1.6 * ESCALA            # rad/s pico por articulacion cerca del tablero (antes 0.85)
T_DESCENSO = 0.6 / ESCALA                   # s del descenso de hover a agarre (antes 1.05)
RITMO_ARCO = 4.0 * ESCALA                   # el arco dura T/ritmo (antes 2.0): con ritmo <= 1 usa la duracion lenta de 5 s
VEL_SERVO = int(min(3000, 1.25 * V_TRANSITO * CUENTAS_RAD))                       # registro de velocidad del servo (pasos/s): holgura 25 % sobre el perfil
ACC_SERVO = int(min(254, max(30, 2.8 * A_TRANSITO * CUENTAS_RAD / 100)))          # registro de aceleracion (x100 pasos/s^2): las esquinas de la ruta piden ~2.8x la aceleracion de diseño
VENTANA_ESQUINAS = 0.20                     # s de media movil para redondear las esquinas de la ruta de tránsito
ERROR_SEGUIMIENTO_MAX = 500                # cuentas (~44 grados): si un servo se queda mas atras que esto respecto a la orden, se detiene (bloqueo o choque)
SUELO_PINZA_MM = 2.0


@dataclass
class Trayectoria:
    juntas: np.ndarray
    segundos: float


class CentradoSmolVLA:
    def __enter__(self):
        python = Path(os.environ.get("SO101_SMOLVLA_PYTHON", sys.executable))
        self.proceso = subprocess.Popen([str(python), "-I", "-u", str(ROOT / "vision_smolvla/worker_centrado.py")],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            respuesta = self.respuesta(30)
            if not respuesta.get("listo"):
                raise RuntimeError("SmolVLA no inició")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.proceso.stdin.close()
        try:
            self.proceso.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proceso.terminate()
            self.proceso.wait(timeout=2)
        finally:
            self.proceso.stdout.close()

    def respuesta(self, timeout):
        with DefaultSelector() as selector:
            selector.register(self.proceso.stdout, EVENT_READ)
            if not selector.select(timeout):
                raise RuntimeError("SmolVLA no respondió a tiempo")
        linea = self.proceso.stdout.readline()
        if not linea:
            raise RuntimeError("SmolVLA terminó sin entregar una respuesta")
        respuesta = json.loads(linea)
        if "error" in respuesta:
            raise RuntimeError(respuesta["error"])
        return respuesta

    def predecir(self, jpeg, altura_mm):
        self.proceso.stdin.write(json.dumps({"jpeg": b64encode(jpeg).decode("ascii"), "altura_mm": altura_mm}) + "\n")
        self.proceso.stdin.flush()
        return self.respuesta(1)


def leer_foto():
    with urlopen(URL_MUNECA, timeout=1) as respuesta:
        jpeg = respuesta.read()
    if not jpeg.startswith(b"\xff\xd8"):
        raise RuntimeError("La muñeca no envió un JPEG")
    return jpeg


def objetivo_centrado(centro, nominal, tcp, correccion_mm):
    """El centro imantado pesa igual que la estimación visual y limita el ajuste a 3 mm."""
    radial = centro / np.linalg.norm(centro)
    tangente = np.array([radial[1], -radial[0]])
    lateral, fondo = np.asarray(correccion_mm, dtype=float)
    visual = tcp[:2] + (lateral * tangente + fondo * radial) / 1000
    ajuste = 0.5 * (visual - nominal)
    radio = np.linalg.norm(ajuste)
    if not np.isfinite(radio):
        raise RuntimeError("Corrección de SmolVLA inválida")
    if radio > 0.003:
        ajuste *= 0.003 / radio
    return nominal + ajuste


from perfil_movimiento import perfil_trapecio, suavizar_juntas


class Ciclo:
    def __init__(self, z_mm=None, origen="d5", destino="d4", ocupacion=None, extra_h=0.028, vertical_hover=True, separate_tilts=False,
                 tipo="pawn", desde="park", hasta="park", tilts_deg=None):
        if desde not in ("park", "play") or hasta not in ("park", "play"):
            raise ValueError("desde/hasta deben ser 'park' o 'play'")
        self.tipo, self.desde, self.hasta = tipo, desde, hasta
        self.cfg = load_config()
        if z_mm is not None:
            self.cfg["board"]["top_z_m"] = z_mm / 1000
        self.cal = json.loads(CAL.read_text())
        self.kin = SO101Kin(cfg=self.cfg)
        self.cp = Contact(self.kin)
        self.board = Board(self.cfg, "black")
        self.centro = self.centro_de(origen)
        parches = json.loads((ROOT / "reports/phase5_handeye/comp_destino_vs_recal.json").read_text())
        self.src = self.centro + self.parche(parches, origen)
        self.dst = self.centro_de(destino) + self.parche(parches, destino)
        self.piezas = json.loads((ROOT.parent / "hardware/model/pieces_info.json").read_text())
        self.alto = self.piezas[tipo]["height_m"]
        ancho = PIECE_W[tipo]
        self.apertura = (ancho + 4 - 0.8) / 14.4
        self.suelta = (ancho + 5 - 0.8) / 14.4
        self.limite_cierre_mm = 11.0 if tipo == "pawn" else round(0.55 * ancho, 1)       # igual que campana.py: 55 % del ancho maximo (el peon, 11.0 mm como hasta ahora)
        vecinos = {casilla: pieza for casilla, pieza in (ocupacion or {}).items() if casilla != origen and ":" not in casilla}
        self.holgura = HolguraArco(self.kin, self.cfg, self.board, vecinos, self.piezas, self.alto, self.apertura, self.suelta)
        self.cfg["control"]["grasp"]["open_cmd_rad"] = self.apertura
        self.fondo = self.board.top_z * 1000
        self.ruta = forma(RUTA)
        self.q_play = self.modelo(self.ruta[-1])
        play, R = self.kin.fk(self.q_play)
        extra = {} if tilts_deg is None else {"tilts_deg": tuple(tilts_deg)}       # con la inclinación ya conocida el plan tarda ~160 ms en vez de ~1.5 s
        self.segmentos, self.info = plan_pick_place(self.kin, self.board, self.cfg, self.src, self.dst, self.alto,
                                                    play, R[:, 2], q0=self.q_play, extra_h=extra_h,
                                                    closing_mode="tangential", z_grasp=self.board.top_z + .026,
                                                    vertical_hover=vertical_hover, separate_tilts=separate_tilts, **extra)
        self.giro, self.hover, self.bajada, self.agarre = self.segmentos[:4]

    def centro_de(self, lab):
        """centro (x, y) de una casilla ('e4') o de una casilla de descarte ('D:L:3' izquierda / 'D:R:3' derecha)"""
        if lab.startswith("D:"):
            _, lado, indice = lab.split(":")
            return self.board.discard_slot("left" if lado.upper() == "L" else "right", int(indice))[:2]
        return self.board.square_center(lab)[:2]

    @staticmethod
    def parche(parches, lab):
        """compensacion medida de la casilla (mm -> m); fuera del tablero no hay mapa de compensacion"""
        if lab.startswith("D:"):
            return np.zeros(2)
        return np.asarray(parches[lab]) / 1000

    def modelo(self, raw):
        return to_model({**dict(zip(ARM, raw)), "gripper": 2872}, self.cfg, self.cal)[:5]

    def raw(self, q):
        posiciones = q_to_raw(q, self.cfg, self.cal)
        return [posiciones[n] for n in ARM]

    def validar(self, perfil, apertura, altura_mm, fase=""):
        for q in perfil.juntas:
            self.raw(q)
            if np.any((q < self.kin.lo) | (q > self.kin.hi)) or abs(q[4]) > 1.2:
                raise RuntimeError("La trayectoria excede los límites articulares")
            if self.cp(q, apertura)[2] < self.fondo + altura_mm:
                raise RuntimeError("La pinza invade el margen físico del tablero")
            distancia, casilla, _ = self.holgura.revisar(q, fase)
            if distancia is not None and distancia < HOLGURA:
                raise RuntimeError(f"Holgura insuficiente frente a {casilla}")
        return perfil

    def concatenar(self, muestras_raw, vel, altura_mm, apertura, fase=""):
        ruta, segundos = perfil_trapecio(np.vstack(muestras_raw), vel, A_TRANSITO, HZ)
        return self.validar(Trayectoria(np.array([self.modelo(r) for r in ruta]), segundos), apertura, altura_mm, fase)

    def aproximacion(self, raw):
        if estado_brazo(raw) != self.desde:
            raise RuntimeError(f"El ciclo empieza en {self.desde.upper()} y el brazo está en {estado_brazo(raw).upper()}")
        extension = [[self.raw(s.sample_q(t)) for t in np.linspace(0, s.T, 21)] for s in (self.giro, self.hover)]
        inicio = [raw, self.ruta] if self.desde == "park" else [raw]            # desde PLAY no hace falta recorrer la ruta PARK -> PLAY
        return self.concatenar([*inicio, *extension], V_TRANSITO, 60, self.apertura)

    def cartesiana(self, segmento, q, apertura, vel=VEL_SOBRE_TABLERO):
        muestras = [q]
        tiempo = np.linspace(0, segmento.T, int(np.ceil(segmento.T * HZ)) + 1)
        for t in tiempo[1:]:
            p, _, z, x = segmento.sample(t)
            q, info = self.kin.ik(p, z, x, q0=q, max_iters=40, margin=.035)
            if info["pos_err_m"] > .0015 or info["ang_err_rad"] > np.radians(3):
                raise RuntimeError("La trayectoria cartesiana no es alcanzable")
            muestras.append(q)
        juntas = np.asarray(muestras)
        pico = np.abs(np.diff(juntas, axis=0)).max() * (len(juntas) - 1) / segmento.T
        return self.validar(Trayectoria(juntas, segmento.T * max(1.0, pico / vel)), apertura,
                            SUELO_PINZA_MM, segmento.label)

    def descenso(self, q, xy):
        p, R = self.kin.fk(q)
        nominal, _ = self.kin.fk(self.hover.q1)
        if np.linalg.norm(p - nominal) > .010 or p[2] < self.board.top_z + .067:
            raise RuntimeError("La muñeca no alcanzó el hover de captura")
        objetivo = np.r_[xy, self.bajada.p1[2]]
        tramo = Segment(p, objetivo, R[:, 2], self.bajada.z1, self.bajada.x_des, T_DESCENSO)
        return self.cartesiana(tramo, q, self.apertura), objetivo

    def transporte(self, q, objetivo):
        p, R = self.kin.fk(q)
        if np.linalg.norm(p - objetivo) > .007 or self.cp(q, self.apertura)[2] < self.fondo + SUELO_PINZA_MM:
            raise RuntimeError("La posición medida de agarre salió del margen")
        self.agarre.p0 = self.agarre.p1 = p
        self.agarre.z0 = self.agarre.z1 = R[:, 2]
        self.agarre.x_des = R[:, 0]
        plan = con_arco(self.segmentos, self.kin, self.holgura, self.dst, q, VEL_SOBRE_TABLERO, RITMO_ARCO,
                        q_agarre=q, altura_suelta=.003)
        arco = next(s for s in plan if s.label == ARCO)
        return self.cartesiana(arco, q, self.apertura), arco.p1

    def regreso(self, q):
        p, R = self.kin.fk(q)
        arriba = np.r_[p[:2], max(p[2], self.board.top_z + .080)]
        salida = Segment(p, arriba, R[:, 2], R[:, 2], R[:, 0], 1.2, label="retirada")
        subida = self.cartesiana(salida, q, self.suelta)
        alto = JointSegment(subida.juntas[-1], self.q_play, 1.0)
        puente = [self.raw(alto.sample_q(t)) for t in np.linspace(0, 1, 24)]
        fin = [self.ruta[::-1]] if self.hasta == "park" else []                    # hasta PLAY se queda arriba, listo para el siguiente paso
        return self.concatenar([[self.raw(v) for v in subida.juntas], puente, *fin],
                                V_TRANSITO, SUELO_PINZA_MM, self.suelta, "retirada")

    def simular(self):
        ida = self.aproximacion((self.ruta[0] if self.desde == "park" else self.ruta[-1]).astype(int))
        bajada, objetivo = self.descenso(ida.juntas[-1], self.src)
        arco, _ = self.transporte(bajada.juntas[-1], objetivo)
        vuelta = self.regreso(arco.juntas[-1])
        return ida, bajada, arco, vuelta


def configuraciones(tipo):
    """Configuraciones de agarre en el mismo orden de preferencia que campana.py en modo partida (hover siempre vertical): peones 28 y 20 mm de hover extra;
    el resto de piezas, más bajo (20 ... -26 mm) para dejar altura libre bajo las piezas altas; cada una sin y con inclinaciones separadas."""
    alturas = (28, 20) if tipo == "pawn" else (20, 12, 6, 0, -6, -12, -20, -26)
    return [dict(extra_h=h / 1000, vertical_hover=True, separate_tilts=st) for h in alturas for st in (False, True)]


CACHE_CONFIG = ROOT / "reports/rapido_cache.json"


def _leer_cache():
    try:
        return json.loads(CACHE_CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def _intentar(base, config):
    """Construye y simula un Ciclo con una configuración. -> (ciclo | None, mensaje)"""
    try:
        with redirect_stdout(io.StringIO()):
            ciclo = Ciclo(**base, **config)
            ciclo.simular()
        return ciclo, ""
    except (RuntimeError, ValueError, KeyError, StopIteration, AttributeError) as exc:       # AttributeError: plan con tramos cartesianos que este ciclo no sabe muestrear
        return None, f"{type(exc).__name__}: {exc}"


def _probar(base, config):
    """Para los procesos hijos: -> (ok, config con la inclinación encontrada | mensaje)"""
    ciclo, motivo = _intentar(base, config)
    if ciclo is None:
        return False, motivo
    return True, {**config, "tilts_deg": [int(round(ciclo.info["tilt_deg"]))]}


class Planificador:
    """Grupo de procesos ya calentados para probar varias configuraciones de agarre a la vez (la búsqueda completa tarda ~1.7 s en paralelo y ~13 s en serie)."""

    def __init__(self, procesos=8):
        self.pool = ProcessPoolExecutor(max_workers=procesos, mp_context=multiprocessing.get_context("forkserver"))
        self.calentamiento = [self.pool.submit(os.getpid) for _ in range(procesos)]

    def probar(self, base, configuraciones):
        futuros = [self.pool.submit(_probar, base, c) for c in configuraciones]
        return [f.result() for f in futuros]

    def cerrar(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cerrar()


def construir(origen, destino, tipo="pawn", ocupacion=None, desde="park", hasta="park", planificador=None, z_mm=None):
    """Primer Ciclo válido entre varias configuraciones de agarre. La que funcionó (con su inclinación) se guarda en reports/rapido_cache.json, así
    la próxima vez basta ~0.3 s. -> (ciclo | None, motivo)"""
    base = dict(z_mm=z_mm, origen=origen, destino=destino, ocupacion=ocupacion, tipo=tipo, desde=desde, hasta=hasta)
    clave = f"{tipo}:{origen}>{destino}"
    cache = _leer_cache()
    if clave in cache:
        ciclo, _ = _intentar(base, cache[clave])
        if ciclo is not None:
            return ciclo, ""
    if planificador is not None:
        resultados = planificador.probar(base, configuraciones(tipo))
    else:
        resultados = []
        for config in configuraciones(tipo):
            resultados.append(_probar(base, config))
            if resultados[-1][0]:
                break
    for ok, dato in resultados:
        if ok:
            ciclo, motivo = _intentar(base, dato)
            if ciclo is None:
                continue
            cache[clave] = dato
            try:
                CACHE_CONFIG.write_text(json.dumps(cache, indent=1))
            except OSError:
                pass
            return ciclo, ""
    motivos = sorted({dato for ok, dato in resultados if not ok})
    return None, motivos[0] if motivos else "sin configuración válida"


class Actuadores:
    def __init__(self, d, ciclo):
        self.d, self.ciclo = d, ciclo
        self.pinza = IDS["gripper"]
        self.sync = GroupSyncWrite(d.ph, d.pk, 42, 2)
        self.error_max = 0

    def asentar(self, maximo, tolerancia=6):
        """Espera a que el brazo se detenga (dos lecturas seguidas casi iguales) en vez de dormir un tiempo fijo; nunca mas de `maximo` s."""
        fin = monotonic() + maximo
        previo = self.estado()
        while monotonic() < fin:
            sleep(0.012)
            actual = self.estado()
            if max(abs(a - b) for a, b in zip(actual, previo)) <= tolerancia:
                return actual
            previo = actual
        return previo

    def estado(self):
        raw = [self.d.r2(IDS[n], 56) for n in ARM]
        if any(r is None for r in raw):
            raise RuntimeError("Lectura incompleta de encoders")
        return raw

    def activar(self, inicial):
        for n, pos in zip(ARM, inicial):
            self.d.setup(IDS[n], ACC_SERVO, VEL_SERVO, 400)
            self.d.goal(IDS[n], pos)
        self.d.setup(self.pinza, 30, 700, 250)
        self.d.goal(self.pinza, self.pos_pinza())
        for i in IDS.values():
            self.d.torque_on(i)
        self.d.goal(self.pinza, g_to_raw(self.ciclo.apertura))

    def pos_pinza(self):
        pos = self.d.r2(self.pinza, 56)
        if pos is None:
            raise RuntimeError("Pinza sin respuesta")
        return pos

    def mover(self, perfil, apertura):
        inicio = monotonic()
        for k, q in enumerate(perfil.juntas):
            t = inicio + perfil.segundos * k / (len(perfil.juntas) - 1)
            sleep(max(0, t - monotonic()))
            for n, r in zip(ARM, self.ciclo.raw(q)):
                self.sync.addParam(IDS[n], [r & 255, r >> 8])
            estado = self.sync.txPacket()
            self.sync.clearParam()
            if estado != 0:
                raise RuntimeError("No se pudo enviar la trayectoria al bus")
            if k % 5 == 0:
                medido = self.estado()
                self.error_max = max(self.error_max, max(abs(a - b) for a, b in zip(medido, self.ciclo.raw(q))))
                if self.error_max > ERROR_SEGUIMIENTO_MAX:
                    raise RuntimeError(f"Un servo no sigue la orden (retraso de {self.error_max:.0f} cuentas): posible bloqueo o choque")
                medida = self.ciclo.modelo(medido)
                if self.ciclo.cp(medida, apertura)[2] < self.ciclo.fondo + SUELO_PINZA_MM:
                    raise RuntimeError("La pinza llegó al margen físico del tablero")
                self.vigilar()

    def vigilar(self):
        for i in IDS.values():
            corriente = self.d.current_mA(i)
            temp = self.d.temp(i)
            if corriente is not None and corriente > 600 and (self.d.current_mA(i) or 0) > 600:
                raise RuntimeError(f"Sobrecorriente en servo {i}")
            if temp is not None and temp > 58 and (self.d.temp(i) or 0) > 58:
                raise RuntimeError(f"Sobretemperatura en servo {i}")

    def cerrar(self):
        origen = self.pos_pinza()
        limite = g_to_raw((self.ciclo.limite_cierre_mm - .8) / 14.4)
        self.d.setup(self.pinza, 25, 430, GRIP_TQ_CLOSE)
        self.d.goal(self.pinza, limite)
        fin = monotonic() + 2.6
        muestras = deque()
        pos = origen
        while monotonic() < fin:
            pos = self.pos_pinza()
            if pos >= limite - 60:
                raise RuntimeError("La pinza cerró sin encontrar la pieza")
            ahora = monotonic()
            muestras.append((ahora, pos))
            while len(muestras) > 1 and ahora - muestras[1][0] >= .12:
                muestras.popleft()
            if ahora - muestras[0][0] >= .12:
                cuentas = [p for _, p in muestras]
                if min(cuentas) - origen > 80 and max(cuentas) - min(cuentas) <= 6:
                    self.d.goal(self.pinza, pos + PRELOAD)
                    return pos
            sleep(.025)
        raise RuntimeError(f"No se confirmó el agarre (pinza en {pos} cuentas)")

    def abrir(self):
        objetivo = g_to_raw(self.ciclo.suelta)
        self.d.setup(self.pinza, 30, 650, 250)
        self.d.goal(self.pinza, objetivo)
        fin = monotonic() + 1.1
        while monotonic() < fin:
            if abs(self.pos_pinza() - objetivo) <= 18:
                return
            sleep(.02)
        raise RuntimeError("La pinza no alcanzó la apertura de suelta")

    def sostener(self):
        for n in ARM:
            i = IDS[n]
            p = self.d.r2(i, 56)
            if p is not None:
                self.d.goal(i, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tablero-z-mm", type=float, help="altura absoluta medida de la superficie")
    ap.add_argument("--foto", type=Path, help="usa esta foto para probar el modelo en simulación")
    ap.add_argument("--salida", type=Path, help="guarda el JPEG y las mediciones del ciclo")
    ap.add_argument("--go", action="store_true", help="ejecuta el ciclo en el robot")
    a = ap.parse_args()
    if a.go and a.tablero_z_mm is None:
        ap.error("indica la altura confirmada del tablero imantado con --tablero-z-mm")
    if a.tablero_z_mm is not None and not np.isfinite(a.tablero_z_mm):
        ap.error("la altura debe ser finita")
    if a.go and a.foto:
        ap.error("el robot requiere una captura fresca")
    if a.salida and a.salida.exists():
        ap.error("usa una carpeta nueva para la salida")
    z_mm = a.tablero_z_mm if a.tablero_z_mm is not None else load_config()["board"]["top_z_m"] * 1000
    ciclo = Ciclo(z_mm)
    if not a.go and a.foto is None:
        ida, bajada, arco, vuelta = ciclo.simular()
        print(json.dumps({"modo": "simulación", "aproximacion_s": ida.segundos,
                          "descenso_s": bajada.segundos, "arco_s": arco.segundos,
                          "retirada_y_park_s": vuelta.segundos}))
        return
    print(json.dumps(ejecutar(ciclo, real=a.go, foto_archivo=a.foto, salida=a.salida)), flush=True)


def ejecutar(ciclo, real=True, foto_archivo=None, salida=None, modelo_caliente=None, usar_vision=True):
    d = Driver(ciclo.cfg["real_robot"]["port"]) if real else None
    actuadores = Actuadores(d, ciclo) if d else None
    moviendo = False
    t_descenso = t_cierre = None
    try:
        inicial = actuadores.estado() if d else ciclo.ruta[0].astype(int)
        aproximacion = ciclo.aproximacion(inicial)
        if d and usar_vision:
            leer_foto()
        contexto = CentradoSmolVLA() if usar_vision and modelo_caliente is None else nullcontext(modelo_caliente)
        with contexto as modelo:
            inicio = monotonic()
            if d:
                if not np.array_equal(inicial, actuadores.estado()):
                    raise RuntimeError("La pose cambió mientras cargaba SmolVLA")
                moviendo = True
                actuadores.activar(inicial)
                actuadores.mover(aproximacion, ciclo.apertura)
                actuadores.asentar(.12 if usar_vision else .06)
            q = ciclo.modelo(actuadores.estado()) if d else aproximacion.juntas[-1]
            p, _ = ciclo.kin.fk(q)
            t_aprox = monotonic() - inicio
            reloj = monotonic()
            foto = (leer_foto() if d else foto_archivo.read_bytes()) if modelo is not None else None
            prediccion = modelo.predecir(foto, p[2] * 1000) if modelo is not None else None
            xy = objetivo_centrado(ciclo.centro, ciclo.src, p, prediccion["correccion_mm"]) if prediccion else ciclo.src
            bajada, objetivo = ciclo.descenso(q, xy)
            t_centrado = (monotonic() - reloj) * 1000
            if prediccion:
                print(f"SmolVLA {prediccion['ms']:.1f} ms | foto, corrección y plan {t_centrado:.0f} ms", flush=True)
            if salida:
                salida.mkdir(parents=True)
                if foto:
                    (salida / "hover.jpg").write_bytes(foto)
                (salida / "centrado.json").write_text(json.dumps({"smolvla": prediccion, "tcp_mm": (p * 1000).tolist(),
                                                                   "ajuste_xy_mm": ((xy - ciclo.src) * 1000).tolist()}, indent=2) + "\n")
            if d:
                reloj = monotonic()
                actuadores.mover(bajada, ciclo.apertura)
                actuadores.asentar(.10)
                q = ciclo.modelo(actuadores.estado())
                if np.linalg.norm(ciclo.kin.fk(q)[0] - objetivo) > .006:
                    raise RuntimeError("El descenso no llegó al punto de agarre")
                t_descenso = monotonic() - reloj
                reloj = monotonic()
                pos = actuadores.cerrar()
                q = ciclo.modelo(actuadores.estado())
                t_cierre = monotonic() - reloj
                print(f"Agarre confirmado en {pos} cuentas", flush=True)
            else:
                q = bajada.juntas[-1]
            arco, destino = ciclo.transporte(q, objetivo)
            reloj = monotonic()
            if d:
                actuadores.mover(arco, ciclo.apertura)
                actuadores.asentar(.08)
                q = ciclo.modelo(actuadores.estado())
                if np.linalg.norm(ciclo.kin.fk(q)[0] - destino) > .006:
                    raise RuntimeError("El brazo no llegó a la posición de suelta")
                actuadores.abrir()
            else:
                q = arco.juntas[-1]
            t_arco = monotonic() - reloj
            regreso = ciclo.regreso(q)
            if d:
                actuadores.mover(regreso, ciclo.suelta)
                actuadores.asentar(.2)
                if estado_brazo(actuadores.estado()) != ciclo.hasta:
                    raise RuntimeError(f"No se confirmó {ciclo.hasta.upper()}")
                if ciclo.hasta == "park":                                            # en PLAY se sigue sosteniendo la pose para encadenar el siguiente paso
                    for i in IDS.values():
                        d.torque_off(i)
                moviendo = False
            resultado = {"modo": "real" if d else "simulación", "smolvla": prediccion,
                         "ajuste_xy_mm": ((xy - ciclo.src) * 1000).tolist(), "centrado_ms": t_centrado,
                         "aproximacion_s": t_aprox if d else aproximacion.segundos,
                         "descenso_programado_s": bajada.segundos, "descenso_s": t_descenso, "cierre_s": t_cierre,
                         "arco_programado_s": arco.segundos,
                         "arco_y_suelta_s": t_arco if d else None, "retirada_y_park_s": regreso.segundos,
                         "escala": ESCALA, "seguimiento_max_cuentas": actuadores.error_max if d else None,
                         "ciclo_s": monotonic() - inicio if d else aproximacion.segundos + bajada.segundos + arco.segundos + regreso.segundos}
            if salida:
                (salida / "ciclo.json").write_text(json.dumps(resultado, indent=2) + "\n")
            return resultado
    finally:
        if d:
            if moviendo:
                actuadores.sostener()
                print("Brazo detenido sosteniendo la última pose", flush=True)
            d.close()


if __name__ == "__main__":
    main()
