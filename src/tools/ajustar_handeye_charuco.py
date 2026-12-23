"""Hand-eye y ajuste por pixeles, con posturas completas reservadas. No activa control."""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'camera_calib'),str(ROOT/'control')]
from localize_platform import load_intrinsics
from servo_hibrido import matriz_pose

def pack(T):return np.r_[cv2.Rodrigues(T[:3,:3])[0].ravel(),T[:3,3]*1000]
def unpack(x):return matriz_pose(x[:3],x[3:]/1000)

def solve_handeye(rows,K,D):
 train=[r for r in rows if r['role']=='fit'];validation=[r for r in rows if r['role']=='validation']
 if len(train)<6 or len(validation)<2:raise ValueError('Faltan posturas completas de ajuste y validacion')
 Fs=[];Cs=[]
 for row in train:
  s=row['samples'][0];F=np.array(s['world_tcp_fk']);obj=np.array(s['object_points_m']);pix=np.array(s['image_points_px']);ok,r,t=cv2.solvePnP(obj,pix,K,D,flags=cv2.SOLVEPNP_IPPE)
  if not ok:raise ValueError('PnP de patron falla')
  ok,r,t=cv2.solvePnP(obj,pix,K,D,r,t,True);Fs.append(F);Cs.append(matriz_pose(r,t))
 seeds=[]
 for method in [cv2.CALIB_HAND_EYE_PARK,cv2.CALIB_HAND_EYE_TSAI]:
  try:
   R,t=cv2.calibrateHandEye([F[:3,:3] for F in Fs],[F[:3,3] for F in Fs],[C[:3,:3] for C in Cs],[C[:3,3] for C in Cs],method=method)
   Y=np.eye(4);Y[:3,:3]=R;Y[:3,3]=t.ravel()
   if np.isfinite(Y).all() and np.linalg.det(R)>.99:seeds.append(np.r_[pack(Y),pack(Fs[0]@Y@Cs[0])])
  except cv2.error:pass
 if not seeds:raise ValueError('Movimiento insuficiente para estimar hand-eye')
 def residual(x,records):
  Yi=np.linalg.inv(unpack(x[:6]));W=unpack(x[6:]);errors=[]
  for row in records:
   for s in row['samples']:
    C=Yi@np.linalg.inv(np.array(s['world_tcp_fk']))@W;obj=np.array(s['object_points_m']);uv,_=cv2.projectPoints(obj,cv2.Rodrigues(C[:3,:3])[0],C[:3,3],K,D);errors.extend((uv.reshape(-1,2)-s['image_points_px']).ravel())
  return np.array(errors)
 fits=[least_squares(lambda x:residual(x,train),seed,loss='soft_l1',f_scale=1,max_nfev=600,x_scale='jac') for seed in seeds];best=min(fits,key=lambda r:np.mean(residual(r.x,train)**2));Y=unpack(best.x[:6]);W=unpack(best.x[6:]);per=[]
 for row in rows:
  e=residual(best.x,[row]).reshape(-1,2);per.append(dict(pose=row['pose'],role=row['role'],rms_corner_px=float(np.sqrt(np.mean(np.sum(e**2,axis=1)))),max_corner_px=float(np.linalg.norm(e,axis=1).max())))
 return dict(T_tcp_camera=Y.tolist(),T_camera_tcp=np.linalg.inv(Y).tolist(),T_world_pattern=W.tolist(),metrics=dict(train_rms_corner_px=float(np.sqrt(2*np.mean(residual(best.x,train)**2))),validation_rms_corner_px=float(np.sqrt(2*np.mean(residual(best.x,validation)**2))),per_pose=per,jacobian_singular_values=np.linalg.svd(best.jac,compute_uv=False).tolist(),distance_camera_tcp_mm=float(np.linalg.norm(Y[:3,3])*1000)),activated=False,reference='FK encoders y patron metrico fijo; centro fisico de agarre pendiente validacion')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('folder',type=Path);a=ap.parse_args();rows=json.loads((a.folder/'observaciones.json').read_text());K,D,*_=load_intrinsics('wrist');report=solve_handeye(rows,K,D);(a.folder/'handeye_candidato.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['metrics'],indent=2))

if __name__=='__main__':main()
