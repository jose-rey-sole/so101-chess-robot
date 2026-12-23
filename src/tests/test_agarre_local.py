"""IBVS de agarre con Jacobiano local: convergencia, referencias y cierre bloqueado."""
import sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'camera_calib'),str(ROOT/'control')]
from agarre_local import ajustar,base_local,LocalIBVS,centrar

J=np.array([[-12.,2.],[1.,-8.]])
REF=dict(uv=[600.,450.],area=18000,z_mm=26.,gripper_raw=2866,R_local=np.eye(3).tolist(),operator_validated=True)

def model():
 xy=np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[0,0]],float)
 s=[dict(xy_mm=p.tolist(),uv=(np.array(REF['uv'])+J@p).tolist()) for p in xy]
 return ajustar(s,REF,'pawn','N')

def test_jacobiano_dos_ejes_y_signo_correcto():
 m=model();np.testing.assert_allclose(m['J_px_per_mm'],J,atol=1e-10)
 ibvs=LocalIBVS(m,'pawn','N');err=np.array([1.5,-2.])
 uv=np.array(REF['uv'])-J@err
 np.testing.assert_allclose(ibvs.error_mm(dict(u=uv[0],v=uv[1],area=18000),[0,0]),err)

def test_converge_con_motor_con_retraso_y_exige_tres_confirmaciones():
 m=LocalIBVS(model(),'pawn','N');xy=np.array([-1.6,2.]);steps=[];logs=[]
 def observe():
  uv=np.array(REF['uv'])+J@xy
  return dict(u=uv[0],v=uv[1],area=18000),xy.copy()
 def move(delta):
  assert np.linalg.norm(delta)<=1.+1e-10
  steps.append(delta);xy[:]+=.8*delta
 r=centrar(m,observe,move,logs.append)
 assert r['corrections']>0 and r['error_mm']<=1.
 assert len(logs)>=r['corrections']+3
 assert all(row['norm_mm']<=1. for row in logs[-3:])

def test_medida_perdida_no_permite_cierre_ni_movimiento():
 moves=[]
 with pytest.raises(RuntimeError,match='no veo'):
  centrar(LocalIBVS(model(),'pawn','N'),lambda:(None,[0,0]),moves.append,lambda _:None)
 assert not moves

@pytest.mark.parametrize('change', ['height','opening','orientation'])
def test_rechaza_extrapolacion_de_altura_apertura_y_orientacion(change):
 p=np.array([0.,.15,.026]);R=base_local(p);g=2866
 if change=='height':p[2]=.068
 if change=='opening':g+=100
 if change=='orientation':R=R@np.diag([-1.,-1.,1.])
 with pytest.raises(RuntimeError):LocalIBVS(model(),'pawn','N').validate_pose(p,R,g)


def test_base_no_modifica_la_pose_original():
 p=np.array([.005,.15,.026]);copy=p.copy();B=base_local(p)
 np.testing.assert_array_equal(p,copy);np.testing.assert_allclose(B.T@B,np.eye(3),atol=1e-12)

def test_modelo_invalidado_por_cambio_de_ganancias_no_se_usa():
 m=model();m['invalidated_reason']='medido con P16; perfil activo P32'
 with pytest.raises(RuntimeError,match='recalibracion pendiente'):LocalIBVS(m,'pawn','N')

def test_ruido_y_salto_a_otra_pieza_no_se_aceptan():
 m=LocalIBVS(model(),'pawn','N');m.error_mm(dict(u=600,v=450,area=18000),[0,0])
 with pytest.raises(RuntimeError,match='salto'):m.error_mm(dict(u=650,v=450,area=18000),[0,0])
 with pytest.raises(RuntimeError,match='incompatible'):m.error_mm(dict(u=600,v=450,area=40000),[0,0])

def test_modelo_malo_o_de_un_solo_eje_no_se_activa():
 s=model()['samples']
 for sample in s:sample['xy_mm'][1]=0
 with pytest.raises(ValueError):ajustar(s,REF,'pawn','N')
 s=model()['samples'];s[1]['uv'][0]+=40
 with pytest.raises(ValueError):ajustar(s,REF,'pawn','N')

def test_no_convergencia_y_error_grande_paran():
 def observe():return dict(u=624,v=448,area=18000),[0,0]
 with pytest.raises(RuntimeError,match='recorrido|converge'):
  centrar(LocalIBVS(model(),'pawn','N'),observe,lambda _:None,lambda _:None)
 with pytest.raises(RuntimeError,match='>6 mm'):
  centrar(LocalIBVS(model(),'pawn','N'),lambda:(dict(u=600,v=530,area=18000),[0,0]),lambda _:None,lambda _:None)

def test_sin_modelo_se_detiene_antes_de_escribir_al_robot(monkeypatch,tmp_path):
 import pick_place_real as pp
 pose=dict(shoulder_pan=2058,shoulder_lift=1881,elbow_flex=1974,wrist_flex=3086,wrist_roll=2061,gripper=2750)
 class ReadOnly:
  def r2(self,i,reg):return pose[next(n for n,k in pp.IDS.items() if k==i)]
  def close(self):pass
  def goal(self,*args):raise AssertionError('No debe enviar movimientos sin calibracion')
 monkeypatch.setattr(pp,'Driver',lambda _:ReadOnly())
 monkeypatch.setattr(sys,'argv',['pick_place_real','d7','d5','--go','--arco_continuo','--centrado_final','--modelo_agarre_local',str(tmp_path/'no_existe.json')])
 with pytest.raises(RuntimeError,match='Falta calibracion local'):pp.main()


def test_seguimiento_region_identifica_desplazamiento_subpixel_y_rechaza_ocultacion():
 import cv2
 from agarre_local import TemplateFeature
 rng=np.random.default_rng(12)
 image=cv2.GaussianBlur(rng.integers(20,230,(720,1280,3),dtype=np.uint8),(5,5),1.)
 K=np.array([[800.,0,640],[0,800.,360],[0,0,1.]])
 ref,tracker=TemplateFeature.create(image,dict(u=600.,v=400.,area=18000),K,np.zeros(5))
 moved=cv2.warpAffine(image,np.float32([[1,0,2.3],[0,1,-1.6]]),(1280,720))
 got=tracker.measure(moved)
 np.testing.assert_allclose([got['u']-ref['uv'][0],got['v']-ref['uv'][1]],[2.3,-1.6],atol=.2)
 with pytest.raises(RuntimeError,match='seguir la misma pieza'):
  tracker.measure(np.full_like(image,127))
