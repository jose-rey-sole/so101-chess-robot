from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "camera_calib"))
from ibvs_ficha import alineacion_valida, medir_base, paso_centrado_agarre
from servo_hibrido import BaseFija


def test_alineacion_respeta_la_holgura_según_el_eje_de_cierre():
    residual = np.array([.00106, .00070])
    assert alineacion_valida(residual, np.array([.96, 0.]), .0012)
    assert not alineacion_valida(residual, residual, .0012)
    assert alineacion_valida(np.array([0., .002]), np.array([1., 0.]), .0012)
    assert not alineacion_valida(np.array([0., .00201]), np.array([1., 0.]), .0012)


def test_correccion_del_agarre_amortigua_el_cambio_de_sentido():
    primero = np.array([2.14, -1.06]) / 1000.
    invertido = np.array([-1.43, .77]) / 1000.
    np.testing.assert_allclose(paso_centrado_agarre(primero), .65 * primero)
    np.testing.assert_allclose(paso_centrado_agarre(invertido, primero), .45 * invertido)
    np.testing.assert_allclose(paso_centrado_agarre(primero / 2, primero), .65 * primero / 2)


@pytest.mark.parametrize("color, bgr", [("N", (20, 25, 90)), ("B", (147, 168, 247))])
@pytest.mark.parametrize("a_altura_de_agarre", [False, True])
def test_mide_la_base_de_la_casilla_y_descarta_la_vecina(color, bgr, a_altura_de_agarre):
    K = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
    D = np.zeros(5)
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1., -1., -1.])
    pose[:3, 3] = [-.02, -.04, .15]
    pinza = (pose @ [.001, .002, .06, 1.])[:3]
    imagen = np.full((720, 1280, 3), [10, 105, 250], dtype=np.uint8)
    angulo = np.linspace(0., 2 * np.pi, 96, endpoint=False)

    def dibujar_base(x, y):
        base = np.c_[x + .012 * np.cos(angulo), y + .012 * np.sin(angulo), np.zeros(len(angulo))]
        pixeles, _ = cv2.projectPoints(base, cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3], K, D)
        cv2.fillConvexPoly(imagen, pixeles.reshape(-1, 2).round().astype(np.int32), bgr)

    dibujar_base(.033, 0.)
    assert medir_base(imagen, np.zeros(3), (.033, .028), color, K, D, pose, pinza,
                      a_altura_de_agarre=a_altura_de_agarre) is None

    dibujar_base(.004, -.003)
    delta = medir_base(imagen, np.zeros(3), (.033, .028), color, K, D, pose, pinza,
                      a_altura_de_agarre=a_altura_de_agarre)
    np.testing.assert_allclose(delta, [.003, -.005], atol=.0003)


def test_detecta_la_ficha_oscura_cuando_la_sombra_rojiza_oculta_su_contorno():
    K = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
    D = np.zeros(5)
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1., -1., -1.])
    pose[:3, 3] = [-.02, -.04, .15]
    origen = np.zeros(3)
    pinza = (pose @ [0., 0., .060, 1.])[:3]
    imagen = np.full((720, 1280, 3), [20, 120, 220], dtype=np.uint8)
    cv2.rectangle(imagen, (405, 0), (690, 235), (8, 25, 101), -1)
    lado = (.033, .028)
    args = (origen, lado, "N", K, D, pose, pinza)
    assert medir_base(imagen, *args) is None

    angulo = np.linspace(0., 2 * np.pi, 96, endpoint=False)
    base = np.c_[.003 + .012 * np.cos(angulo), -.002 + .012 * np.sin(angulo), np.zeros(len(angulo))]
    uv, _ = cv2.projectPoints(base, cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3], K, D)
    cv2.fillConvexPoly(imagen, uv.reshape(-1, 2).round().astype(np.int32), (32, 34, 55))
    delta = medir_base(imagen, *args)
    np.testing.assert_allclose(delta, [.003, -.002], atol=.0003)


@pytest.mark.parametrize("color, bgr", [("N", (20, 35, 55)), ("B", (150, 175, 235))])
def test_fija_mide_el_arco_de_la_ficha_en_la_casilla_correcta(color, bgr):
    camara = BaseFija.__new__(BaseFija)
    camara.board = SimpleNamespace(top_z=0.)
    camara.K = np.array([[1000., 0., 640.], [0., 1000., 360.], [0., 0., 1.]])
    camara.D = np.zeros(5)
    camara.T = np.eye(4)
    camara.T[:3, :3] = np.diag([1., -1., -1.])
    camara.T[:3, 3] = [.03, -.07, .40]
    camara.ref = np.full((720, 1280, 3), [0, 210, 14], dtype=np.uint8)
    imagen = camara.ref.copy()
    R = camara.T[:3, :3].T
    r = cv2.Rodrigues(R)[0]
    t = -R @ camara.T[:3, 3]
    origen, _ = cv2.projectPoints(np.zeros((1, 3)), r, t, camara.K, camara.D)
    camara.pixeles = {("g", 8): origen.reshape(2)}
    angulo = np.linspace(0., 2 * np.pi, 96, endpoint=False)

    def dibujar_base(x, y):
        base = np.c_[x + .011 * np.cos(angulo), y + .011 * np.sin(angulo), np.zeros(len(angulo))]
        pixeles, _ = cv2.projectPoints(base, r, t, camara.K, camara.D)
        cv2.fillConvexPoly(imagen, pixeles.reshape(-1, 2).round().astype(np.int32), bgr)

    dibujar_base(.033, 0.)
    assert camara.medir_ficha(imagen, "g8", color) is None

    dibujar_base(.002, -.002)
    np.testing.assert_allclose(camara.medir_ficha(imagen, "g8", color), [.002, -.002], atol=.0006)
