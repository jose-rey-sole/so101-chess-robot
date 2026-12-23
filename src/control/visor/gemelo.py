"""Renderiza la escena de Fusion con la posición y la telemetría de la partida."""
import json
import os
from pathlib import Path
import sys
import threading
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import chess
import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "control"))
from chess_board import Board
from mirror_raw_readonly import CAL, to_model
from so101_kin import load_config

MODELO = ROOT.parent / "hardware/model/robot_workspace/robot_workspace.xml"
TIPOS = dict(peon=chess.PAWN, torre=chess.ROOK, caballo=chess.KNIGHT,
             alfil=chess.BISHOP, dama=chess.QUEEN, rey=chess.KING)
MAX_PIEZAS = {chess.ROOK: 10, chess.KNIGHT: 10, chess.BISHOP: 10, chess.QUEEN: 9}
JUNTAS = ("J_shoulder_pan", "J_shoulder_lift", "J_elbow_flex", "J_wrist_flex", "J_wrist_roll_Robonine")
PINZA = ("J_engranaje", "J_dedo_1", "J_dedo_2")
RESALTE = (1.0, 0.72, 0.25, 1)
PARK_RAW = dict(shoulder_pan=970, shoulder_lift=926, elbow_flex=3080,
                wrist_flex=2221, wrist_roll=2060, gripper=2750)


class Escena:
    """Posiciona las mallas del MJCF usando el marco de la partida y las juntas reales."""

    def __init__(self, tablero, ancho, alto):
        self.tablero = tablero
        raiz = ET.parse(MODELO).getroot()
        compiler = raiz.find("compiler")
        compiler.set("meshdir", str(MODELO.parent / compiler.get("meshdir", ".")))
        global_ = raiz.find("visual/global")
        global_.set("offwidth", str(ancho))
        global_.set("offheight", str(alto))

        mundo = raiz.find("worldbody")
        posicion_casillas = np.array([tablero.square_center(s) for s in chess.SQUARE_NAMES])
        entorno = mundo.find("body[@name='entorno_fijo']")
        tablero_cad = entorno.find("geom[@name='colision_tablero']")
        centro_cad = np.fromstring(tablero_cad.get("pos"), sep=" ")
        semialtura = np.fromstring(tablero_cad.get("size"), sep=" ")[2]
        ajuste = posicion_casillas.mean(axis=0) - centro_cad
        ajuste[2] -= semialtura
        nombres_casillas = {}
        for geom in entorno.findall("geom"):
            nombre = geom.get("name")
            if "loseta" not in nombre and geom is not tablero_cad:
                continue
            pos = np.fromstring(geom.get("pos"), sep=" ") + ajuste
            geom.set("pos", " ".join(map(str, pos)))
            if geom is not tablero_cad:
                indice = np.argmin(np.linalg.norm(posicion_casillas[:, :2] - pos[:2], axis=1))
                nombres_casillas[chess.SQUARE_NAMES[indice]] = nombre
        if len(nombres_casillas) != 64:
            raise ValueError("El MJCF debe tener una loseta por casilla")

        piezas = {}
        for body in mundo.findall("body"):
            libre = body.find("freejoint")
            if libre is None:
                continue
            nombre = body.get("name")
            pieza, color, _ = nombre.split("_", 2)
            body.remove(libre)
            body.set("mocap", "true")
            pos = np.fromstring(body.get("pos"), sep=" ") + ajuste
            casilla = int(np.argmin(np.linalg.norm(posicion_casillas[:, :2] - pos[:2], axis=1)))
            piezas.setdefault((color == "blanca", TIPOS[pieza]), []).append((nombre, casilla))
            body.set("pos", "0 0 -1")

        # Una promoción reutiliza la malla del color y tipo correspondientes.
        for (color, tipo), pool in piezas.items():
            cantidad = MAX_PIEZAS.get(tipo, len(pool))
            original = mundo.find(f"body[@name='{pool[0][0]}']")
            geom = original.find("geom[@class='visual']")
            for indice in range(len(pool), cantidad):
                nombre = f"promocion_{int(color)}_{tipo}_{indice}"
                body = ET.SubElement(mundo, "body", name=nombre, mocap="true", pos="0 0 -1")
                attrs = {k: v for k, v in geom.attrib.items() if k != "name"}
                ET.SubElement(body, "geom", attrs)
                pool.append((nombre, None))

        self.modelo = m = mujoco.MjModel.from_xml_string(ET.tostring(raiz, encoding="unicode"))
        self.datos = mujoco.MjData(m)
        self.articulaciones = [m.joint(n).qposadr.item() for n in JUNTAS]
        self.pinza = [m.joint(n).qposadr.item() for n in PINZA]
        self.cierre_max = m.joint(PINZA[0]).range[1]
        self.carrera_mm = m.joint(PINZA[1]).range[1]
        self.piezas = {k: [(m.body(n).mocapid.item(), s) for n, s in pool] for k, pool in piezas.items()}
        self.casillas = {s: m.geom(n).id for s, n in nombres_casillas.items()}
        for sq, geom in self.casillas.items():
            casilla = chess.parse_square(sq)
            rgb = (185, 220, 155) if (chess.square_file(casilla) + chess.square_rank(casilla)) % 2 else (229, 133, 47)
            m.geom_matid[geom] = -1
            m.geom_rgba[geom] = (*[c / 255 for c in rgb], 1.)
        self.colores = m.geom_rgba.copy()

    def actualizar(self, estado, park):
        m, d = self.modelo, self.datos
        tele = estado["tele"]
        q = np.array(park, float)
        vivo = all(v is not None for v in tele["q"][:5])
        if vivo:
            q[:5] = np.radians(tele["q"][:5])
        if tele.get("grip_mm") is not None:
            q[5] = (tele["grip_mm"] - .8) / 14.4
        d.qpos[self.articulaciones] = q[:5]
        # El MJCF de Fusion mide cierre desde abierto. La telemetría mide apertura.
        cierre = self.cierre_max - np.clip(q[5], 0., self.cierre_max)
        carrera = self.carrera_mm * cierre / self.cierre_max
        d.qpos[self.pinza] = (cierre, carrera, -carrera)

        d.mocap_pos[:] = (0, 0, -1)
        tablero = chess.Board(estado["fen"])
        for (color, tipo), piezas in self.piezas.items():
            casillas = set(tablero.pieces(tipo, color))
            disponibles = []
            for mocap, inicial in piezas:
                if inicial in casillas:
                    self._poner(mocap, inicial)
                    casillas.remove(inicial)
                else:
                    disponibles.append(mocap)
            for mocap, casilla in zip(disponibles, sorted(casillas)):
                self._poner(mocap, casilla)

        m.geom_rgba[:] = self.colores
        if plan := estado.get("plan"):
            for extremo in ("desde", "hasta"):
                casilla = self.casillas.get(plan.get(extremo))
                if casilla is not None:
                    m.geom_rgba[casilla] = RESALTE
        mujoco.mj_kinematics(m, d)
        return vivo

    def _poner(self, mocap, casilla):
        self.datos.mocap_pos[mocap] = self.tablero.square_center(chess.square_name(casilla))


class Gemelo:
    nombre_modelo = "Robot_workspace_prueba_gripper"

    def __init__(self, estado, ancho=960, alto=1080):
        self.estado, self.ancho, self.alto = estado, ancho, alto
        self.jpg, self.error = None, ""
        cfg = load_config()
        self.tablero = Board(cfg, cfg["real_robot"]["plays"])
        self.park = to_model(PARK_RAW, cfg, json.loads(CAL.read_text()))
        threading.Thread(target=self._bucle, daemon=True).start()

    def _bucle(self):
        try:
            escena = Escena(self.tablero, self.ancho, self.alto)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (0., .18, .07)
            cam.distance, cam.azimuth, cam.elevation = .82, -90, -39
            opciones = mujoco.MjvOption()
            opciones.geomgroup[3] = 0
            opciones.sitegroup[3] = 0
            with mujoco.Renderer(escena.modelo, self.alto, self.ancho) as renderer:
                while True:
                    inicio = time.monotonic()
                    try:
                        estado = self.estado()
                        vivo = escena.actualizar(estado, self.park)
                        renderer.update_scene(escena.datos, camera=cam, scene_option=opciones)
                        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
                        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 0
                        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                        texto = f"Encoders · {estado['tele']['fase']}" if vivo else "Reposo estimado · PARK"
                        if estado["modo"] == "simulado":
                            texto = "Simulado"
                        cv2.putText(img, texto.replace("·", "|"), (24, self.alto - 28),
                                    cv2.FONT_HERSHEY_SIMPLEX, .85, (225, 225, 225), 2, cv2.LINE_AA)
                        self.jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
                        self.error = ""
                    except Exception as exc:
                        self.error = str(exc)
                        print("gemelo:", exc, flush=True)
                        time.sleep(1)
                    time.sleep(max(0., .1 - (time.monotonic() - inicio)))
        except Exception as exc:
            self.error = str(exc)
            print("gemelo no disponible:", exc, flush=True)
