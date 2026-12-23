from pathlib import Path
import sys

import numpy as np
import chess
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "control"))
from ciclo_magnetico import Ciclo, objetivo_centrado
import ciclo_magnetico
import jugar


def test_centrado_combina_la_pose_con_el_centro_imantado():
    centro = np.array([0.0, 0.21])
    nominal = np.array([0.005, 0.20])
    tcp = np.array([0.006, 0.196, 0.084])
    np.testing.assert_allclose(objetivo_centrado(centro, nominal, tcp, [1, 2]),
                               [0.006, 0.199])
    assert np.isclose(np.linalg.norm(objetivo_centrado(centro, nominal, tcp, [30, 0]) - nominal), .003)


def test_ciclo_imantado_planifica_ida_traslado_y_regreso():
    ciclo = Ciclo(.3)
    ida = ciclo.aproximacion([969, 944, 3101, 2243, 2055])
    np.testing.assert_allclose(ida.juntas[-1], ciclo.hover.q1, atol=.002)
    descenso, agarre = ciclo.descenso(ida.juntas[-1], ciclo.src)
    arco, suelta = ciclo.transporte(descenso.juntas[-1], agarre)
    regreso = ciclo.regreso(arco.juntas[-1])
    np.testing.assert_allclose(ciclo.kin.fk(arco.juntas[-1])[0], suelta, atol=.0015)
    np.testing.assert_allclose(regreso.juntas[-1], ciclo.modelo(ciclo.ruta[0]), atol=.001)
    assert arco.segundos < 3.0


def test_partida_reutiliza_plan_y_smolvla_para_d5(monkeypatch):
    turno = {**jugar.TURNO, "magnetico": True, "modelo_magnetico": object()}
    monkeypatch.setattr(jugar, "TURNO", turno)
    ocupacion = {"d5": "pawn", "h8": "king", "a1": "king"}
    pasos = [("d5", "d4", "pawn", chess.BLACK)]
    assert jugar.alcanzable(pasos, ocupacion)
    plan = turno["plan_magnetico"]

    def simular_ejecucion(ciclo, *, modelo_caliente, usar_vision):
        assert ciclo is plan
        assert modelo_caliente is turno["modelo_magnetico"]
        assert usar_vision
        return {"ciclo_s": 17.1}

    monkeypatch.setattr(ciclo_magnetico, "ejecutar", simular_ejecucion)
    assert jugar.mover(pasos, ocupacion=ocupacion) == (True, "")
    assert turno["aparcado_magnetico"]
    assert jugar.preparar_magnetico(pasos, {**ocupacion, "d4": "pawn"}) is None


def test_calibracion_de_la_vista_lateral():
    carpeta = jugar.ROOT / "vision_yolo/real_nueva"
    imagen = cv2.imread(str(carpeta / "00_vacio.jpg"))
    previa = np.load(jugar.HE / "lattice_fija_px.npy")
    reticula = jugar.rejilla(imagen, previa)
    assert reticula is not None
    assert len(jugar.no_vacias(imagen, reticula)) < 3
    assert reticula[0, 0, 1] > reticula[0, -1, 1]  # a8 abajo, h8 arriba
