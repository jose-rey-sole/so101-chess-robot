"""Ajusta marcador->TCP contra FK y extrinseca fija candidata. No activa PBVS."""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from servo_hibrido import PBVS,matriz_pose

def fit_anchor(observations,world_camera,pb):
 camera_world=np.linalg.inv(world_camera);train=[r for r in observations if r['role']=='fit'];validation=[r for r in observations if r['role']=='validation']
 if len(train)<5 or len(validation)<2:raise ValueError('Faltan posturas independientes de ajuste y validacion')
 def matrix(x):return matriz_pose(x[:3],x[3:]/1000)
 def residual(x,records):
  Xinv=np.linalg.inv(matrix(x));values=[]
  for row in records:
   for s in row['samples']:
    T=camera_world@np.array(s['world_tcp_fk'])@Xinv
    if np.min((pb.cuadrado@T[:3,:3].T+T[:3,3])[:,2])<=0:return np.full(sum(len(r['samples']) for r in records)*8,1e4)
    uv,_=cv2.projectPoints(pb.cuadrado,cv2.Rodrigues(T[:3,:3])[0],T[:3,3],pb.K,pb.D);values.extend((uv.reshape(4,2)-s['pixels']).ravel())
  return np.asarray(values)
 first=train[0]['samples'][0];pix=np.array(first['pixels'],np.float32);ok,rs,ts,_=cv2.solvePnPGeneric(pb.cuadrado,pix,pb.K,pb.D,flags=cv2.SOLVEPNP_IPPE_SQUARE)
 seeds=[]
 if ok:
  for r,t in zip(rs,ts):
   X=np.linalg.inv(world_camera@matriz_pose(r,t))@np.array(first['world_tcp_fk']);seeds.append(np.r_[cv2.Rodrigues(X[:3,:3])[0].ravel(),X[:3,3]*1000])
 if not seeds:raise ValueError('No hay soluciones iniciales')
 fits=[least_squares(lambda x:residual(x,train),seed,loss='soft_l1',f_scale=1.,max_nfev=500,x_scale='jac') for seed in seeds];best=min(fits,key=lambda r:np.mean(residual(r.x,train)**2));X=matrix(best.x)
 singular=np.linalg.svd(best.jac,compute_uv=False);diagnostics=[]
 for row in observations:
  err=residual(best.x,[row]).reshape(-1,2);diagnostics.append(dict(pose=row['pose'],role=row['role'],rms_px=float(np.sqrt(np.mean(np.sum(err**2,axis=1)))),max_corner_px=float(np.linalg.norm(err,axis=1).max())))
 metrics=dict(fit_rms_px=float(np.sqrt(np.mean(residual(best.x,train)**2))),validation_rms_px=float(np.sqrt(np.mean(residual(best.x,validation)**2))),per_pose=diagnostics,jacobian_singular_values=singular.tolist(),solver_success=bool(best.success),marker_tcp_distance_mm=float(np.linalg.norm(X[:3,3])*1000))
 return X,metrics

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('folder',type=Path);a=ap.parse_args()
 observations=json.loads((a.folder/'observaciones.json').read_text());camera=json.loads((ROOT/'reports/vision_tablero_nuevo/calibrar_d5_20261203_002557/pbvs_tablero_candidato.json').read_text());old=json.loads((ROOT/'reports/calibracion_magnetico/20261202_215141/pbvs_id18_provisional.json').read_text());pb=PBVS(old)
 X,metrics=fit_anchor(observations,np.array(camera['mundo_camara']),pb)
 candidate=dict(mundo_camara=camera['mundo_camara'],marca_tcp=X.tolist(),id_marca=18,lado_marca_mm=10,marca_tcp_calibrada=False,estado='Ajuste multivista contra FK; pendiente validacion fisica independiente',metrics=metrics,source=str(a.folder))
 (a.folder/'anclaje_candidato.json').write_text(json.dumps(candidate,indent=2));print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
