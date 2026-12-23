import sys
from pathlib import Path
import cv2,numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'camera_calib'),str(Path(__file__).resolve().parents[1]/'control')]
from ajustar_anclaje_id18 import fit_anchor
from servo_hibrido import PBVS,matriz_pose

def data():
 pb=PBVS(dict(mundo_camara=np.eye(4).tolist(),marca_tcp=np.eye(4).tolist(),lado_marca_mm=10))
 X=matriz_pose(np.array([.2,-.1,.3]),np.array([.01,-.02,.10]));rows=[]
 for i in range(9):
  M=matriz_pose(np.array([.15*np.sin(i),.2*np.cos(i),.1*i]),np.array([.015*np.sin(i),.01*np.cos(i),.25+.002*i]));F=M@X
  uv,_=cv2.projectPoints(pb.cuadrado,cv2.Rodrigues(M[:3,:3])[0],M[:3,3],pb.K,pb.D)
  rows.append(dict(pose=i,role='validation' if i in [3,6] else 'fit',samples=[dict(world_tcp_fk=F.tolist(),pixels=uv.reshape(4,2).tolist())]))
 return pb,X,rows

def test_recupera_transformacion_y_valida_posturas_excluidas():
 pb,X,rows=data();got,metrics=fit_anchor(rows,np.eye(4),pb)
 np.testing.assert_allclose(got,X,atol=1e-5)
 assert metrics['validation_rms_px']<1e-3

def test_error_en_validacion_no_se_oculta_ajustando_esas_posturas():
 pb,X,rows=data()
 for row in rows:
  if row['role']=='validation':row['samples'][0]['pixels']=(np.array(row['samples'][0]['pixels'])+[8.,0]).tolist()
 got,metrics=fit_anchor(rows,np.eye(4),pb)
 np.testing.assert_allclose(got,X,atol=1e-5)
 assert metrics['validation_rms_px']>4

def test_rechaza_posturas_insuficientes():
 pb,_,rows=data()
 with pytest.raises(ValueError,match='Faltan'):fit_anchor(rows[:3],np.eye(4),pb)
