"""Estimacion offline con casillas identificadas en una captura especifica; extrinseca CAD nominal."""
import json,sys
from pathlib import Path
import cv2,numpy as np,mujoco
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'camera_calib'),str(ROOT/'control')]
from localize_platform import load_intrinsics
from so101_kin import SO101Kin,load_config
from mirror_raw_readonly import CAL,to_model
from chess_board import Board

def main():
 p=ROOT/'reports/vision_tablero_nuevo/alinear_d5_20261203_010841';im=cv2.imread(str(p/'wrist.jpg'));gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);K,D,*_=load_intrinsics('wrist');obj=[];pix=[]
 for col,row,quad in [(-1,1,[[341,427],[527,412],[539,576],[350,588]]),(2,2,[[940,541],[1113,518],[1131,676],[956,705]]),(3,1,[[1093,359],[1246,342],[1270,491],[1114,515]]),(3,-1,[[1032,69],[1177,63],[1210,194],[1060,204]])]:
  for (dx,dy),uv in zip([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]],quad):obj.append([(col+dx)*.033,(row+dy)*.028,0]);pix.append(uv)
 obj=np.array(obj);pixels=np.array(pix,np.float32).reshape(-1,1,2)
 refined=cv2.cornerSubPix(gray,pixels.copy(),(7,7),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,50,.01)).reshape(-1,2)
 if np.max(np.linalg.norm(refined-pixels.reshape(-1,2),axis=1))>12:raise RuntimeError('Refinado se aleja de esquinas identificadas')
 ok,r,t=cv2.solvePnP(obj,refined,K,D,flags=cv2.SOLVEPNP_IPPE)
 ok,r,t=cv2.solvePnP(obj,refined,K,D,r,t,True,flags=cv2.SOLVEPNP_ITERATIVE)
 pred,_=cv2.projectPoints(obj,r,t,K,D);err=np.linalg.norm(pred.reshape(-1,2)-refined,axis=1)
 cfg=load_config();kin=SO101Kin(cfg=cfg);center=Board(cfg,'black').square_center('d5');R=cv2.Rodrigues(r)[0]
 # Casilla local: +u derecha de imagen=-X base; +v abajo=+Y base.
 Wlocal=np.eye(4);Wlocal[:3,:3]=np.diag([-1.,1.,-1.]);Wlocal[:3,3]=center
 Clocal=np.eye(4);Clocal[:3,:3]=R;Clocal[:3,3]=t.ravel();Wc=Wlocal@np.linalg.inv(Clocal)
 state=json.loads((p/'pose.json').read_text());q=to_model(state['raw'],cfg,json.loads(CAL.read_text()))[:5];kin._set(q);mujoco.mj_forward(kin.model,kin.data);cid=kin.model.camera('wrist_cam').id;sid=kin.model.site('tcp').id
 CADcam=np.eye(4);CADcam[:3,:3]=kin.data.cam_xmat[cid].reshape(3,3)@np.diag([1,-1,-1]);CADcam[:3,3]=kin.data.cam_xpos[cid]
 CADtcp=np.eye(4);CADtcp[:3,:3]=kin.data.site_xmat[sid].reshape(3,3);CADtcp[:3,3]=kin.data.site_xpos[sid]
 estimated=Wc@np.linalg.inv(CADcam)@CADtcp
 result=dict(corners=16,reprojection_rms_px=float(np.sqrt(np.mean(err**2))),max_corner_px=float(err.max()),camera_world_mm=(Wc[:3,3]*1000).tolist(),tcp_estimated_mm=(estimated[:3,3]*1000).tolist(),offset_xy_mm=((estimated[:2,3]-center[:2])*1000).tolist(),cad_fk_mm=state['tcp_mm'],assumptions='Correspondencia casillas identificadas; dimensiones 33x28 mm; camara-TCP del CAD nominal, no medida fisica',control_applied=False)
 show=im.copy()
 for uv in refined:cv2.circle(show,tuple(np.rint(uv).astype(int)),4,(0,255,255),1)
 cv2.imwrite(str(p/'esquinas_refinadas.jpg'),show);(p/'estimacion_nominal.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
