"""Buzón local y versionado entre el visor y la partida que gobierna el brazo."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

REPORTES = Path(__file__).resolve().parents[1] / "reports"
REINICIAR = 21
PERMITIDAS = {
    "configurando": {"config"},
    "turno_humano": {"rendirse", "nueva"},
    "turno_operador": {"jugada", "rendirse", "nueva"},
    "corona_humana": {"corona"},
    "corona_robot": {"cambiada"},
    "fin": {"nueva"},
}


def leer_json(ruta):
    try:
        valor = json.loads(Path(ruta).read_text())
        return valor if isinstance(valor, dict) else {}
    except (OSError, ValueError):
        return {}


def escribir_json(ruta, datos):
    ruta = Path(ruta)
    with tempfile.NamedTemporaryFile(mode="w", dir=ruta.parent, prefix=f".{ruta.name}.", delete=False) as f:
        temporal = Path(f.name)
        try:
            json.dump(datos, f, ensure_ascii=False, indent=1)
            f.flush()
            os.replace(temporal, ruta)
        finally:
            temporal.unlink(missing_ok=True)


class Buzon:
    def __init__(self, ruta=REPORTES / "orden_visor.json"):
        self.ruta = Path(ruta)

    @contextmanager
    def bloqueo(self):
        with self.ruta.with_suffix(".lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    @staticmethod
    def vigente(orden, visor, n, ahora):
        ts = orden.get("ts")
        return (visor.get("partida") is not None and orden.get("partida") == visor["partida"]
                and orden.get("n") == n and orden.get("fase_id") == visor.get("fase_id")
                and isinstance(ts, (int, float)) and 0 <= ahora - ts <= 20
                and orden.get("orden") in PERMITIDAS.get(visor.get("fase"), ()))

    def enviar(self, accion, datos, estado):
        visor = estado.get("visor", {})
        n = len(estado.get("jugadas", ()))
        if datos.get("partida") != visor.get("partida") or datos.get("n") != n or datos.get("fase_id") != visor.get("fase_id"):
            return None
        orden = dict(datos, orden=accion, ts=time.time(), id=uuid.uuid4().hex)
        with self.bloqueo():
            if not self.vigente(orden, visor, n, time.time()):
                return None
            if visor.get("fase_consumida") == visor.get("fase_id"):
                return None
            if self.vigente(leer_json(self.ruta), visor, n, time.time()):
                return None
            escribir_json(self.ruta, orden)
        return orden["id"]

    def pendiente(self, estado):
        return self.vigente(leer_json(self.ruta), estado.get("visor", {}),
                            len(estado.get("jugadas", ())), time.time())

    def tomar(self, estado):
        with self.bloqueo():
            orden = leer_json(self.ruta)
            if not orden:
                return None
            if orden.get("partida") != estado["visor"]["partida"]:
                return None
            self.ruta.unlink(missing_ok=True)
            if not self.vigente(orden, estado["visor"], len(estado["jugadas"]), time.time()):
                return None
            tipo = orden["orden"]
            if tipo == "jugada" and orden.get("uci") not in estado["visor"].get("legales", ()):
                return None
            if tipo == "corona" and orden.get("pieza") not in ("q", "r", "b", "n"):
                return None
            if tipo == "rendirse" and (orden.get("bando") not in ("w", "b")
                    or (orden["bando"] == "b" and estado.get("modo_partida") != "dos")):
                return None
            if tipo == "config" and (orden.get("modo") not in ("stockfish", "dos")
                    or any(not isinstance(orden.get(k), str) for k in ("nombre", "nombre2"))
                    or type(orden.get("elo")) is not int or not 1350 <= orden["elo"] <= 2850):
                return None
            return orden


class OrdenPartida(Exception):
    def __init__(self, orden):
        self.orden = orden


class CanalPartida:
    def __init__(self, estado, guardar, carpeta, buzon=None):
        self.estado, self.guardar = estado, guardar
        self.buzon = buzon or Buzon()
        self.datos = {"partida": uuid.uuid4().hex, "carpeta": carpeta.name, "pid": os.getpid()}
        estado["visor"] = self.datos

    def fase(self, fase, *, aviso="", **datos):
        self.datos.update(fase=fase, fase_id=uuid.uuid4().hex, aviso=aviso,
                          promocion=None, legales=[])
        self.datos.update(datos)
        self.guardar()

    def leer(self):
        orden = self.buzon.tomar(self.estado)
        if orden:
            self.datos["ack"] = orden["id"]
            self.datos["fase_consumida"] = self.datos["fase_id"]
            self.guardar()
            if orden["orden"] in ("rendirse", "nueva"):
                raise OrdenPartida(orden)
        return orden

    def esperar(self, accion):
        while True:
            orden = self.leer()
            if orden and orden["orden"] == accion:
                return orden
            time.sleep(.15)
