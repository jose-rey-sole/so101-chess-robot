import sys
from pathlib import Path
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'camera_calib'),str(Path(__file__).resolve().parents[1]/'control')]
from servo_hibrido import PBVS

def solver():
    return PBVS(dict(mundo_camara=np.eye(4).tolist(),marca_tcp=np.eye(4).tolist()))

def pose(deg=0,x=0):
    a=np.radians(deg);T=np.eye(4);T[:3,:3]=[[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]];T[:3,3]=[x,0,.25];return T

def test_inicio_ambiguo_no_se_inventa_referencia():
    pb=solver();assert pb.seleccionar_pose([(pose(),.5),(pose(60),.53)],now=1) is None

def test_continuidad_selecciona_segunda_solucion_si_primera_salta():
    pb=solver();assert pb.seleccionar_pose([(pose(),.4),(pose(60),.8)],now=1) is not None
    got=pb.seleccionar_pose([(pose(60),.5),(pose(1),.53)],now=1.1)
    np.testing.assert_allclose(got,pose(1))

def test_salto_y_referencia_caducada_no_devuelven_pose_antigua():
    pb=solver();pb.seleccionar_pose([(pose(),.4)],now=1)
    assert pb.seleccionar_pose([(pose(60),.4)],now=1.1) is None
    assert pb.seleccionar_pose([(pose(),.5),(pose(60),.53)],now=2) is None
    assert pb.seleccionar_pose([],now=2.1) is None

def test_movimiento_traslacional_grande_se_rechaza():
    pb=solver();pb.seleccionar_pose([(pose(),.4)],now=1)
    assert pb.seleccionar_pose([(pose(x=.02),.4)],now=1.1) is None

def test_anclaje_declarado_provisional_no_produce_objetivo_tcp():
    pb=PBVS(dict(mundo_camara=np.eye(4).tolist(),marca_tcp=np.eye(4).tolist(),marca_tcp_calibrada=False))
    with pytest.raises(RuntimeError,match='provisional'):pb.medir(None)
