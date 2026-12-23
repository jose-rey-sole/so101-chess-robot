import sys
from pathlib import Path
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'camera_calib')]
from agarre_local import ajustar_con_altura,ajustar_derivadas_altura,LocalIBVS

J=np.array([[9.,.1,2.],[.5,-8.,-9.]])
REF=dict(operator_validated=True,uv=[560.,350.],area=12000,z_mm=38.)

def samples():
    xyz=np.array([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1.5],[0,0,-1.5],[1,1,.5],[-1,-1,-.5]],float)
    return [dict(xyz_mm=p.tolist(),uv=(np.array(REF['uv'])+J@p).tolist()) for p in xyz]

def test_cambio_solo_de_altura_no_provoca_correccion_lateral():
    m=ajustar_con_altura(samples(),REF,'pawn','N');servo=LocalIBVS(m,'pawn','N')
    uv=np.array(REF['uv'])+J[:,2]*1.
    np.testing.assert_allclose(servo.error_mm(dict(u=uv[0],v=uv[1],area=12000,height_mm=39.),[0,0]),0,atol=1e-10)

def test_recupera_error_xy_con_altura_distinta_y_rechaza_extrapolacion():
    servo=LocalIBVS(ajustar_con_altura(samples(),REF,'pawn','N'),'pawn','N')
    xyz=np.array([.5,-.7,1.]);uv=np.array(REF['uv'])+J@xyz
    measure=dict(u=uv[0],v=uv[1],area=12000,height_mm=39.)
    np.testing.assert_allclose(servo.error_mm(measure,xyz[:2]),-xyz[:2],atol=1e-10)
    with pytest.raises(RuntimeError,match='altura'):servo.error_mm({**measure,'height_mm':42},[0,0])
    measure.pop('height_mm')
    with pytest.raises(RuntimeError,match='altura'):servo.error_mm(measure,[0,0])

def test_no_acepta_calibracion_sin_excitar_z_o_inconsistente():
    s=samples()
    for row in s:row['xyz_mm'][2]=0
    with pytest.raises(ValueError,match='XYZ'):ajustar_con_altura(s,REF,'pawn','N')
    s=samples();s[1]['uv'][0]+=30
    with pytest.raises(ValueError,match='inconsistente'):ajustar_con_altura(s,REF,'pawn','N')

def test_derivadas_con_origen_arbitrario_no_validan_centro_fisico():
    s=samples()
    for row in s:row['uv']=(np.array(row['uv'])+[20.,-15.]).tolist()
    model=ajustar_derivadas_altura(s,{**REF,'operator_validated':False},'pawn','N')
    np.testing.assert_allclose(model['J_z_px_per_mm'],J[:,2],atol=1e-10)
    assert not model['reference']['operator_validated']
    with pytest.raises(RuntimeError,match='referencia no validada'):LocalIBVS(model,'pawn','N')
