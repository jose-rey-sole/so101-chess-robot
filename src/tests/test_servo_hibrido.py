from pathlib import Path
import sys

import cv2
import numpy as np
import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "camera_calib"))
from servo_hibrido import IBVS, PBVS
import jugar


def test_pbvs_compone_la_pose_del_tcp_y_rechaza_marca_ausente():
    camara = np.eye(4)
    camara[0, 3] = .10
    marca_tcp = np.eye(4)
    marca_tcp[0, 3] = .02
    pbvs = PBVS({"mundo_camara": camara, "marca_tcp": marca_tcp})
    ancho, alto = pbvs.resolucion
    imagen = np.full((alto, ancho), 255, np.uint8)
    assert pbvs.medir(cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)) is None
    lado = 180
    u, v = np.rint(pbvs.K[:2, 2] - lado / 2).astype(int)
    diccionario = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    imagen[v:v + lado, u:u + lado] = cv2.aruco.generateImageMarker(diccionario, 10, lado)
    imagen = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)
    medida = pbvs.medir(imagen)
    assert medida is not None
    np.testing.assert_allclose(medida, camara @ pbvs.medir_marca(imagen) @ marca_tcp)
    assert .15 < medida[2, 3] < .24


def test_ibvs_transformacion_de_error_en_pixeles():
    ibvs = IBVS("pawn")
    z = 83.7
    ku = 1 / (ibvs.a + ibvs.b * (z - ibvs.z_ref))
    kv = np.polyval(ibvs.k, z)
    u = ibvs.c + (ibvs.m - ibvs.sesgo) * ku
    v = np.polyval(ibvs.v0, z)
    ibvs.detectar = lambda *_a, **_k: {"u": u + 2 * ku, "v": v - 3 * kv}
    np.testing.assert_allclose(ibvs.medir(None, z), [-.002, .003])


def test_ibvs_respaldo_radial_para_otras_piezas_y_alturas():
    ibvs = IBVS("knight")
    assert ibvs.radial_respaldo
    z = 105.0
    ku = 1 / (ibvs.a + ibvs.b * (z - ibvs.z_ref))
    z_rad = float(np.clip(z, ibvs.z_min - 5, ibvs.z_max + 5))
    kv = np.polyval(ibvs.k, z_rad)
    u = ibvs.c + (ibvs.m - ibvs.sesgo) * ku
    v = np.polyval(ibvs.v0, z_rad)
    ibvs.detectar = lambda *_a, **_k: {"u": u - 1 * ku, "v": v + 2 * kv}
    np.testing.assert_allclose(ibvs.medir(None, z, color="B"), [.001, -.002])


def test_partida_envia_pbvs_ibvs_y_6_pasos_a_todas_las_piezas(monkeypatch, tmp_path):
    monkeypatch.setattr(jugar, "TURNO", {**jugar.TURNO, "arco": False, "vision_hibrida": tmp_path})
    ocupacion = {"d5": "pawn", "c4": "king", "g8": "knight"}
    for args in (
        jugar.args_arco("d5", "d4", "pawn", chess.BLACK, ocupacion),
        jugar.args_arco("g8", "f6", "knight", chess.BLACK, ocupacion),
        jugar.args_arco("d5", "D:L:0", "pawn", chess.WHITE, ocupacion, paso_unico=False),
        jugar.args_arco("d5", "c4", "pawn", chess.BLACK, ocupacion, paso_unico=False),
    ):
        assert "--arco_continuo" in args
        assert args[-2:] == ["--vision_hibrida", str(tmp_path)]
