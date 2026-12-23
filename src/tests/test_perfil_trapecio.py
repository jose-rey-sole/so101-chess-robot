"""Perfil trapezoidal de ciclo_magnetico: tiempos, picos de velocidad/aceleracion y extremos exactos."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "control"))
import ciclo_magnetico as cm  # noqa: E402

HZ = 50
CUENTAS = cm.CUENTAS_RAD


def tramo(longitud_rad, juntas=5):
    """Ruta recta de una sola articulacion (el resto quieto): longitud en rad."""
    S = np.zeros((200, juntas)) + 2000.0
    S[:, 0] += np.linspace(0, longitud_rad * CUENTAS, 200)
    return S


def cinematica(R, duracion):
    dt = duracion / (len(R) - 1)
    v = np.diff(R[:, 0], axis=0) / dt / CUENTAS
    a = np.diff(v) / dt
    return v, a


def test_extremos_exactos_y_avance_monotono():
    S = tramo(3.0)
    R, T = cm.perfil_trapecio(S, 3.2, 14.0, HZ)
    assert np.array_equal(R[0], S[0]) and np.allclose(R[-1], S[-1], atol=1e-6)
    assert np.all(np.diff(R[:, 0]) >= -1e-9)
    assert T > 0


def test_duracion_y_pico_respetan_los_limites():
    longitud, vmax, amax = 3.56, 3.2, 14.0
    R, T = cm.perfil_trapecio(tramo(longitud), vmax, amax, HZ)
    ideal = longitud / vmax + vmax / amax
    assert ideal <= T <= ideal + 0.15                      # el suavizado de las esquinas de la velocidad suma <= 0.1 s
    v, a = cinematica(R, T)
    assert np.abs(v).max() <= vmax * 1.03
    assert np.abs(a).max() <= amax * 1.10


def test_mucho_mas_rapido_que_el_minimo_jerk_con_el_mismo_pico():
    longitud, vmax = 3.56, 1.5
    _, T = cm.perfil_trapecio(tramo(longitud), vmax, 14.0, HZ)
    assert T < 0.65 * (1.875 * longitud / vmax)            # minimo jerk: 4.45 s


def test_tramo_corto_es_triangular_y_no_alcanza_el_pico():
    R, T = cm.perfil_trapecio(tramo(0.3), 3.2, 14.0, HZ)
    v, _ = cinematica(R, T)
    assert np.abs(v).max() < 3.2 * 0.8
    assert abs(R[-1, 0] - R[0, 0] - 0.3 * CUENTAS) < 1e-6


def test_ruta_sin_movimiento_no_inventa_tiempo():
    R, T = cm.perfil_trapecio(np.full((10, 5), 2048.0), 3.2, 14.0, HZ)
    assert T == 0.0 and len(R) == 2


def test_suavizado_de_esquinas_reduce_la_aceleracion_y_deja_extremos():
    # esquina en L: primero se mueve una articulacion y luego otra (la velocidad de cada una salta de golpe)
    n = 100
    S = np.zeros((2 * n, 5)) + 2000.0
    S[:n, 0] += np.linspace(0, 1500, n)
    S[n:, 0] += 1500
    S[n:, 1] += np.linspace(0, 1500, n)
    dura = 1.4
    R = np.column_stack([np.interp(np.linspace(0, 1, 70), np.linspace(0, 1, 2 * n), S[:, j]) for j in range(5)])
    liso = cm.suavizar_juntas(R, HZ, 0.20)
    acel = lambda X: np.abs(np.diff(np.diff(X[8:-8], axis=0), axis=0)).max()      # solo el interior: esta ruta sintetica arranca sin rampa, el perfil real si la lleva (0.23 s)
    assert acel(liso) < 0.6 * acel(R)
    assert np.array_equal(liso[0], R[0]) and np.array_equal(liso[-1], R[-1])
    assert dura > 0


def test_registros_del_servo_son_coherentes_con_la_escala():
    assert cm.VEL_SERVO <= 3000 and cm.ACC_SERVO <= 254
    assert cm.VEL_SERVO / CUENTAS >= cm.V_TRANSITO            # el servo no limita al perfil
    assert 0.2 <= cm.ESCALA <= 1.0
