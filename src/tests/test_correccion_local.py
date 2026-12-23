import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'control'))
from correccion_local import incremento_articular

J=np.array([[.2,0,0,0,0],[0,.2,.1,0,0],[0,.1,-.1,.05,0]])

def test_incremento_acotado_y_direccion_de_correccion():
    error=np.array([.003,-.002,.001])
    dq=incremento_articular(J,error)
    assert np.max(abs(dq)) <= np.radians(.12)
    assert np.linalg.norm(J@dq) <= .00025+1e-10
    assert error@(J@dq)>0

def test_planta_acoplada_con_sesgo_constante_converge_sin_integrar_durante_espera():
    # Simula una orden retenida hasta que responde una planta con sesgo de carga.
    bias=np.array([.01,-.02,.03,0,0]);q=np.zeros(5);goal=q+bias
    target=np.array([.001,-.001,.002])
    for _ in range(80):
        error=target-J@q
        if np.linalg.norm(error)<.0003:break
        goal+=incremento_articular(J,error)
        q=goal-bias
    assert np.linalg.norm(target-J@q)<.0003

def test_rechaza_singularidad_y_no_finitos():
    with pytest.raises(RuntimeError):incremento_articular(np.zeros((3,5)),np.ones(3))
    with pytest.raises(ValueError):incremento_articular(J,np.array([np.nan,0,0]))
