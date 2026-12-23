import sys
from pathlib import Path
import cv2,numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'camera_calib'),str(Path(__file__).resolve().parents[1]/'control')]
from ajustar_handeye_charuco import solve_handeye
from servo_hibrido import matriz_pose

def data():
 K=np.array([[1000.,0,640],[0,1000.,360],[0,0,1]]);D=np.zeros(5)
 obj=np.array([[x*.03,y*.03,0] for y in range(1,6) for x in range(1,5)])
 Y=matriz_pose(np.array([.1,-.2,.3]),np.array([.01,.02,.09]));W=matriz_pose(np.array([.1,.1,0]),np.array([-.05,-.08,.5]));rows=[]
 for i in range(10):
  F=matriz_pose(np.array([.2*np.sin(i),.2*np.cos(i),.06*i]),np.array([.02*np.sin(i),.015*np.cos(i),.03*np.sin(i*.7)]));C=np.linalg.inv(Y)@np.linalg.inv(F)@W;uv,_=cv2.projectPoints(obj,cv2.Rodrigues(C[:3,:3])[0],C[:3,3],K,D)
  rows.append(dict(pose=i,role='validation' if i in [2,5,8] else 'fit',samples=[dict(world_tcp_fk=F.tolist(),object_points_m=obj.tolist(),image_points_px=uv.reshape(-1,2).tolist())]))
 return rows,K,D,Y

def test_recupera_camera_tcp_y_predice_posturas_reservadas():
 rows,K,D,Y=data();r=solve_handeye(rows,K,D)
 np.testing.assert_allclose(r['T_tcp_camera'],Y,atol=1e-5)
 assert r['metrics']['validation_rms_corner_px']<1e-4 and not r['activated']

def test_valida_con_datos_excluidos_sin_ajustarlos():
 rows,K,D,Y=data()
 for row in rows:
  if row['role']=='validation':row['samples'][0]['image_points_px']=(np.array(row['samples'][0]['image_points_px'])+[5,0]).tolist()
 r=solve_handeye(rows,K,D);np.testing.assert_allclose(r['T_tcp_camera'],Y,atol=1e-5)
 assert r['metrics']['validation_rms_corner_px']>4

def test_rechaza_muestreo_incompleto():
 rows,K,D,Y=data()
 with pytest.raises(ValueError,match='Faltan'):solve_handeye(rows[:4],K,D)
