"""La primera respuesta del motor se conserva aunque cambien modo, motor o proceso."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import chess
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'control'))
import jugar

class Engine:
 def __init__(self):self.calls=0
 def play(self,board,limit,root_moves):
  self.calls+=1
  return SimpleNamespace(move=board.parse_uci('d7d5' if self.calls==1 else 'g8f6'))

def position():
 b=chess.Board();b.push_uci('e2e4');return b

@pytest.mark.parametrize('rapido',[False,True])
def test_primera_eleccion_persistida_antes_de_mover_y_sin_reconsultar(tmp_path,rapido):
 b=position();engine=Engine();state={'fen':b.fen(),'jugadas':['e4']};path=tmp_path/'estado.json'
 first=jugar.elegir_primera_jugada(engine,b,state,path,rapido=rapido)
 assert first.uci()=='d7d5'
 saved=json.loads(path.read_text())
 assert saved['robot_pendiente']=='d7d5' and saved['robot_pendiente_fen']==b.fen()
 assert jugar.elegir_primera_jugada(engine,b,saved,path,rapido=not rapido)==first
 assert engine.calls==1
 # Reiniciar el programa no permite una nueva eleccion para el mismo turno.
 fresh_engine=Engine()
 assert jugar.elegir_primera_jugada(fresh_engine,b,json.loads(path.read_text()),path)==first
 assert fresh_engine.calls==0

def test_estado_incompatible_para_sin_reemplazar_pendiente(tmp_path):
 b=position();state={'robot_pendiente':'d7d5','robot_pendiente_fen':chess.STARTING_FEN};engine=Engine()
 with pytest.raises(RuntimeError,match='otra posicion'):jugar.elegir_primera_jugada(engine,b,state,tmp_path/'s.json')
 assert engine.calls==0 and state['robot_pendiente']=='d7d5'

def test_jugada_guardada_ilegal_no_se_borra_ni_se_sustituye(tmp_path):
 b=position();state={'robot_pendiente':'e2e4','robot_pendiente_fen':b.fen()};engine=Engine()
 with pytest.raises(RuntimeError,match='ya no es legal'):jugar.elegir_primera_jugada(engine,b,state,tmp_path/'s.json')
 assert engine.calls==0 and state['robot_pendiente']=='e2e4'

def test_pendiente_antigua_sin_fen_se_migra_sin_consultar_motor(tmp_path):
 b=position();state={'robot_pendiente':'g8f6'};engine=Engine();path=tmp_path/'s.json'
 assert jugar.elegir_primera_jugada(engine,b,state,path).uci()=='g8f6'
 assert engine.calls==0 and json.loads(path.read_text())['robot_pendiente_fen']==b.fen()

def test_respuesta_invalida_no_dispara_otra_consulta(tmp_path):
 b=position();calls=[]
 class Invalid:
  def play(self,*a,**kw):calls.append(1);return SimpleNamespace(move=None)
 with pytest.raises(RuntimeError,match='segunda eleccion'):jugar.elegir_primera_jugada(Invalid(),b,{},tmp_path/'s.json')
 assert len(calls)==1


def test_captura_ejecuta_los_dos_pasos_sin_simulacion_previa(monkeypatch):
    monkeypatch.setattr(jugar, "TURNO", {
        **jugar.TURNO, "fondo_imantado": True, "centrar_casilla": True,
        "vision_hibrida": "tablero_calibrado",
    })
    pasos = [
        ("d4", "D:L:0", "rook", chess.WHITE),
        ("e5", "d4", "pawn", chess.BLACK),
    ]
    comandos = []

    def ejecutar(args):
        comandos.append(args)
        assert "--solo_simular" not in args
        assert "--sin_centrado" not in args
        return 0, f"[{args[1]}->{args[2]}] hecho"

    posiciones = [
        {"d4": "B", "e5": "N", "e8": "N"},
        {"d4": None, "e5": "N", "e8": "N"},
        {"d4": "N", "e5": None, "e8": "N"},
    ]
    verificaciones = []

    def confirmar(antes, despues):
        verificaciones.append((antes, despues, len(comandos)))
        return True

    monkeypatch.setattr(jugar, "run", ejecutar)
    monkeypatch.setattr(jugar, "confirmar_captura", confirmar)
    ok, detalle = jugar.mover(pasos, ocupacion={"d4": "rook", "e5": "pawn", "e8": "king"},
                              posiciones=posiciones)
    assert ok and detalle == ""
    assert [args[1:3] for args in comandos] == [["d4", "D:L:0"], ["e5", "d4"]]
    assert "--soltar_en_park" in comandos[0] and "--soltar_en_park" not in comandos[1]
    assert verificaciones == [(posiciones[0], posiciones[1], 1)]
    ocupacion = json.loads(comandos[1][comandos[1].index("--ocupacion") + 1])
    assert ocupacion == {"e8": "king"}


@pytest.mark.parametrize(("lecturas", "esperados"), [
    ((False, True), [0, 0, 1]),
    ((False, False), [0, 0]),
    ((RuntimeError("lectura ambigua"),), [0]),
])
def test_captura_solo_reintenta_con_el_tablero_original_confirmado(monkeypatch, lecturas, esperados):
    monkeypatch.setattr(jugar, "TURNO", {
        **jugar.TURNO, "fondo_imantado": True, "centrar_casilla": True,
        "vision_hibrida": "tablero_calibrado",
    })
    pasos = [("d4", "D:L:0", "pawn", chess.WHITE), ("c5", "d4", "pawn", chess.BLACK)]
    posiciones = [{"d4": "B", "c5": "N"}, {"d4": None, "c5": "N"}, {"d4": "N", "c5": None}]
    resultados = iter(lecturas)
    ejecutados = []
    avisos = []

    def mover_paso(indice, *args, **kwargs):
        ejecutados.append(indice)
        return True, ""

    def confirmar(antes, despues):
        assert (antes, despues) == tuple(posiciones[:2])
        resultado = next(resultados)
        if isinstance(resultado, RuntimeError):
            raise resultado
        return resultado

    monkeypatch.setattr(jugar, "_mover_paso", mover_paso)
    monkeypatch.setattr(jugar, "confirmar_captura", confirmar)
    monkeypatch.setattr(jugar, "avisar_y_esperar", lambda *args, **kwargs: avisos.append(kwargs["segundos"]))
    ok, detalle = jugar.mover(pasos, posiciones=posiciones)

    assert ejecutados == esperados
    assert avisos == ([2] if len(lecturas) == 2 else [])
    assert ok is (1 in esperados)
    assert bool(detalle) is not ok


def test_plan_fuera_de_alcance_permite_completar_el_mismo_paso(monkeypatch):
    comandos = []
    pasos_manuales = []

    def ejecutar(args):
        comandos.append(args)
        return jugar.PLAN_NO_DISPONIBLE, "PLAN NO DISPONIBLE: preagarre inalcanzable"

    def completar(src, dst, color):
        pasos_manuales.append((src, dst, color))
        return True

    monkeypatch.setattr(jugar, "run", ejecutar)
    monkeypatch.setattr(jugar, "ask", lambda *_: "m")
    monkeypatch.setattr(jugar, "completar_paso_en_park", completar)
    assert jugar._mover_paso(0, "c8", "f5", "bishop", chess.BLACK, None) == (True, "")
    assert [args[1:3] for args in comandos] == [["c8", "f5"]]
    assert pasos_manuales == [("c8", "f5", chess.BLACK)]


def test_recupera_captura_parcial_y_ejecuta_solo_el_segundo_paso(monkeypatch):
    tablero = chess.Board("rnbqkb1r/pp2pppp/2N2n2/2pp4/8/P7/1PPPPPPP/RNBQKB1R b KQkq - 3 4")
    pasos = jugar.plan_jugada(tablero, tablero.parse_uci("b8c6"), 0)
    posiciones = jugar.posiciones_del_turno(tablero, (), pasos)
    observado = jugar.esperada(tablero, ())
    observado["c6"] = None
    fotogramas = iter(range(4))
    hechos, _ = jugar.confirmar_posiciones(posiciones, lambda: (observado, next(fotogramas)),
                                          lambda imagen: imagen, sleep=lambda _: None)
    assert hechos == 1
    assert posiciones[-1]["c6"] == "N" and posiciones[-1]["b8"] is None

    comandos = []

    def ejecutar(args):
        comandos.append(args)
        return 0, "[b8->c6] hecho"

    monkeypatch.setattr(jugar, "TURNO", {
        **jugar.TURNO, "fondo_imantado": True, "centrar_casilla": True,
        "vision_hibrida": "tablero_calibrado",
    })
    monkeypatch.setattr(jugar, "run", ejecutar)
    ocupacion = {"c6": "knight", "b8": "knight", "e8": "king"}
    assert jugar.mover(pasos, ocupacion=ocupacion, desde=hechos) == (True, "")
    assert [args[1:3] for args in comandos] == [["b8", "c6"]]
    json_ocupacion = comandos[0][comandos[0].index("--ocupacion") + 1]
    assert json.loads(json_ocupacion) == {"e8": "king"}


