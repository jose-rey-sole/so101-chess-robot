import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camera_calib'))
from lectura_ibvs import medir_en_ventana, medir_estable

def test_espera_recuperacion_y_tres_medidas_consistentes():
 values=iter([None,[.01,0],[.001,0],[.0012,0],[.0011,0]])
 ticks=[0];frames=[0]
 def capture():frames[0]+=1;return None,str(frames[0])
 def sleep(t):ticks[0]+=t
 out=medir_estable(capture,lambda _:next(values),clock=lambda:ticks[0],sleep=sleep)
 np.testing.assert_allclose(out,[.0011,0]);assert frames[0]==5

def test_no_acepta_una_imagen_repetida():
 ticks=[0]
 with pytest.raises(RuntimeError,match='tres lecturas'):
  medir_estable(lambda:(None,b'same'),lambda _:np.zeros(2),timeout_s=.5,clock=lambda:ticks[0],sleep=lambda t:ticks.__setitem__(0,ticks[0]+t))


def test_ventana_elije_estimacion_coherente_aunque_se_pierdan_las_ultimas_lecturas():
    muestras = iter([(.015, -.002), (.0148, -.0022), (.009, .006), None])
    ahora = [0.]
    capturas = [0]

    def capturar(_):
        capturas[0] += 1
        return next(muestras, None), str(capturas[0])

    def dormir(segundos):
        ahora[0] += segundos

    centro, validas = medir_en_ventana(capturar, lambda imagen: imagen,
                                      reloj=lambda: ahora[0], dormir=dormir)
    np.testing.assert_allclose(centro, [.0149, -.0021])
    assert ahora[0] == pytest.approx(1.) and validas == 3


def test_reticula_espera_mas_de_un_segundo_por_tres_fotogramas_nuevos():
    ahora = [0.]
    indice = [0]

    def capturar(_):
        indice[0] += 1
        medida = [0.002, 0.] if ahora[0] > 1.2 else None
        return medida, indice[0]

    centro, lecturas = medir_en_ventana(capturar, lambda imagen: imagen, segundos=3.,
                                       min_coherentes=3, espera_minima=.65,
                                       reloj=lambda: ahora[0], dormir=lambda dt: ahora.__setitem__(0, ahora[0] + dt))
    np.testing.assert_allclose(centro, [.002, 0.])
    assert lecturas == 3 and 1.2 < ahora[0] < 3.


def test_reticula_no_confirma_con_una_sola_imagen_repetida():
    ahora = [0.]
    with pytest.raises(RuntimeError, match="sin 3 lecturas"):
        medir_en_ventana(lambda _: ([.002, 0.], b"foto"), lambda imagen: imagen,
                         segundos=3., min_coherentes=3, espera_minima=.65,
                         reloj=lambda: ahora[0], dormir=lambda dt: ahora.__setitem__(0, ahora[0] + dt))
