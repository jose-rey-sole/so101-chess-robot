"""Regresiones del visor y del buzón de la partida, sin cámaras ni puerto serie."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import chess
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "control"), str(ROOT / "control/visor")]
import jugar
from juego import Juego
from visor_canal import Buzon, CanalPartida, escribir_json


def test_buzon_rechaza_ordenes_viejas_cruzadas_y_duplicadas(tmp_path):
    estado = {"jugadas": ["e4"], "modo_partida": "dos"}
    buzon = Buzon(tmp_path / "orden_visor.json")
    canal = CanalPartida(estado, lambda: None, tmp_path, buzon)
    canal.fase("turno_operador", legales=["e7e5"])
    datos = dict(partida=canal.datos["partida"], fase_id=canal.datos["fase_id"], n=1, uci="e7e5")
    assert buzon.enviar("jugada", dict(datos, n=0), estado) is None
    assert buzon.enviar("jugada", dict(datos, partida="otra"), estado) is None
    escribir_json(buzon.ruta, dict(datos, orden="jugada", ts=time.time() - 30))
    assert canal.leer() is None
    id_orden = buzon.enviar("jugada", datos, estado)
    assert id_orden
    assert buzon.enviar("jugada", datos, estado) is None
    assert canal.leer()["id"] == id_orden
    assert buzon.enviar("jugada", datos, estado) is None
    canal.fase("moviendo")
    assert buzon.enviar("jugada", datos, estado) is None


def test_turno_del_operador_persiste_uci_y_rechaza_otra_partida(tmp_path, monkeypatch):
    destino = tmp_path / "estado.json"
    monkeypatch.setattr(jugar, "EST", destino)
    tablero = chess.Board()
    tablero.push_uci("e2e4")
    estado = {"fen": tablero.fen(), "jugadas": ["e4"]}
    ordenes = iter([{"uci": "e7e6"}, {"uci": "c7c5"}])

    def guardar_fase(*args, **kwargs):
        jugar.guardar_estado_estricto(estado, destino)

    canal = SimpleNamespace(fase=guardar_fase, esperar=lambda _: next(ordenes))
    m = jugar.elegir_jugada_pantalla(tablero, estado, canal, {"e7e6"})
    assert m.uci() == estado["robot_pendiente"] == "c7c5"
    assert jugar.elegir_jugada_pantalla(tablero, estado, canal, set()) == m
    estado["robot_pendiente_fen"] = chess.STARTING_FEN
    with pytest.raises(RuntimeError, match="otra posición"):
        jugar.elegir_jugada_pantalla(tablero, estado, canal, set())


@pytest.mark.parametrize(("fen", "uci", "esperadas"), [
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", {"blancas": [], "negras": []}),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", {"blancas": [], "negras": ["p"]}),
    ("4k2r/8/8/8/8/8/8/4K3 b k - 0 1", "e8g8", {"blancas": [], "negras": []}),
])
def test_capturas_salen_de_las_jugadas_no_del_material_restante(fen, uci, esperadas):
    juego = Juego(SimpleNamespace(), SimpleNamespace())
    juego.board = chess.Board(fen)
    juego.board.push_uci(uci)
    assert juego._capturas() == esperadas
    assert '[SetUp "1"]' in juego._pgn()


def test_coronacion_espera_pieza_negra_despues_de_la_confirmacion(tmp_path, monkeypatch):
    estado = {"coronacion_pendiente": {"tipo": "cambiar", "pieza": "n", "hasta": "h1"}}
    monkeypatch.setattr(jugar, "EST", tmp_path / "estado.json")
    fases = []
    canal = SimpleNamespace(fase=lambda *a, **k: fases.append(k), esperar=lambda _: dict(orden="cambiada"))

    def clasificar(esperado, *_):
        assert esperado == {"h1": "N"}
        assert estado["coronacion_pendiente"]["pieza"] == "n"
        if len(fases) == 1:
            raise RuntimeError("falta la pieza")
        return "foto nueva"

    monkeypatch.setattr(jugar, "confirmar_tablero", clasificar)
    assert jugar.confirmar_coronacion(canal, estado) == "foto nueva"
    assert len(fases) == 2
    assert "coronacion_pendiente" not in estado


def test_progreso_de_brazo_no_retrocede_y_reinicia_en_el_siguiente_movimiento(tmp_path, monkeypatch):
    import real

    reportes = tmp_path / "reports"
    reportes.mkdir()
    vivo = reportes / "live_status.json"
    monkeypatch.setattr(real, "ROOT", tmp_path)
    monkeypatch.setattr(real, "VIVO", vivo)
    monkeypatch.setattr(real, "TICKS", reportes / "ticks.csv")
    monkeypatch.setattr(real, "MUESTRAS", reportes / "muestras.csv")
    t = real.Telemetria()
    ahora = time.time()
    t.nueva_etapa("retira pieza", ahora - 1)
    escribir_json(vivo, {"ts": ahora, "phase": "transporte"})
    assert t.telemetria()["paso_brazo"] == 2
    escribir_json(vivo, {"ts": ahora, "phase": "vs"})
    assert t.telemetria()["paso_brazo"] == 2
    t.nueva_etapa("mueve pieza ganadora", ahora)
    escribir_json(vivo, {"ts": ahora, "phase": "elevar antes de girar"})
    assert t.telemetria()["paso_brazo"] == 0
