import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'control'))
from orientacion_radial import transportar_orientacion

def test_mantiene_inclinacion_y_sigue_el_azimut():
    p0=np.array([0.,.2,.07]);p1=np.array([-.004,.2,.07]);tilt=.3
    R=np.array([[1,0,0],[0,np.cos(tilt),-np.sin(tilt)],[0,np.sin(tilt),np.cos(tilt)]])
    got=transportar_orientacion(p0,p1,R)
    np.testing.assert_allclose(got.T@got,np.eye(3),atol=1e-12)
    assert np.isclose(got[2,2],R[2,2])
    radial0=p0[:2]/np.linalg.norm(p0[:2]);radial1=p1[:2]/np.linalg.norm(p1[:2])
    assert np.isclose(radial0@R[:2,2],radial1@got[:2,2])

def test_desplazamiento_solo_radial_no_gira_herramienta():
    R=np.eye(3);np.testing.assert_allclose(transportar_orientacion([.01,.2,.07],[.011,.22,.07],R),R,atol=1e-12)

def test_no_definir_azimut_en_eje_base():
    with pytest.raises(ValueError):transportar_orientacion([0,0,.07],[.01,.1,.07],np.eye(3))
