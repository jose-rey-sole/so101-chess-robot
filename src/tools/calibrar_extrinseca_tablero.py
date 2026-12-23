"""Calibracion nominal multivista camara-TCP con tablero fijo; no acciona pinza."""
import argparse,json,sys,time
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from servo_hibrido import foto,matriz_pose
from so101_kin import load_config,SO101Kin
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from random_squares import Driver,q_to_raw
from calibrate_zero_readonly import Contact
from chess_board import Board
from localize_platform import load_intrinsics
from controller import min_jerk

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--go',action='store_true');a=ap.parse_args()
 cfg=load_config();kin=SO101Kin(cfg=cfg);cal=json.loads(CAL.read_text());K,D,*_=load_intrinsics('wrist');cp=Contact(kin);bus=Driver(cfg['real_robot']['port']);out=ROOT/'reports/extrinseca_tablero'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True);rows=[]
 source=ROOT/'reports/vision_tablero_nuevo/alinear_d5_20261203_010841';image0=cv2.imread(str(source/'wrist.jpg'));points=[];world=[];c=Board(cfg,'black').square_center('d5')
 for col,row,quad in [(-1,1,[[341,427],[527,412],[539,576],[350,588]]),(2,2,[[940,541],[1113,518],[1131,676],[956,705]]),(3,1,[[1093,359],[1246,342],[1270,491],[1114,515]]),(3,-1,[[1032,69],[1177,63],[1210,194],[1060,204]])]:
  for (dx,dy),uv in zip([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]],quad):points.append(uv);world.append([c[0]-(col+dx)*.033,c[1]+(row+dy)*.028,c[2]])
 world=np.array(world);gray0=cv2.cvtColor(image0,cv2.COLOR_BGR2GRAY);points=cv2.cornerSubPix(gray0,np.array(points,np.float32).reshape(-1,1,2),(7,7),(-1,-1),(3,50,.01))
 def read(reg=56):
  raw={n:bus.r2(i,reg) for n,i in IDS.items()}
  if any(v is None for v in raw.values()):raise RuntimeError('Lectura incompleta')
  return raw,to_model(raw,cfg,cal)[:5]
 def guard(q,goal):
  if cp(q,g)[2]-cfg['board']['top_z_m']*1000<45:raise RuntimeError('Holgura menor de 45 mm')
  if np.max(abs(goal-q))>np.radians(14):raise RuntimeError('Seguimiento >14 grados')
  for n in ARM:
   i=IDS[n]
   if bus.r1(i,40)!=1:raise RuntimeError('Torque inactivo')
   for fn,limit in [(bus.current_mA,600),(bus.temp,58)]:
    v=fn(i)
    if v is None:raise RuntimeError('Telemetria incompleta')
    if v>limit and all(x is not None and x>limit for x in [fn(i) for _ in range(3)]):raise RuntimeError('Guarda electrica '+n)
 try:
  raw,q0=read();_,goal0=read(42);g=to_model(raw,cfg,cal)[5];guard(q0,goal0)
  offsets=np.radians([[0,0,0,0,0],[0,0,0,0,4],[0,0,0,0,-4],[0,0,0,2,0],[0,0,0,-2,0],[2,0,0,0,0],[-2,0,0,0,0],[0,0,-2,0,0],[0,0,0,0,0]])
  for delta in offsets:
   for s in np.linspace(0,1,15):
    qq=q0+s*delta
    if cp(qq,g)[2]-cfg['board']['top_z_m']*1000<48:raise RuntimeError('Plan por debajo de 48 mm')
   q_to_raw(goal0+delta,cfg,cal)
  print('PLAN OK',out,flush=True)
  if not a.go:return
  prev=goal0.copy();lastgray=gray0;tracked=points.copy()
  def track(im):
   nonlocal lastgray,tracked,world
   gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);nxt,st,err=cv2.calcOpticalFlowPyrLK(lastgray,gray,tracked,None,winSize=(31,31),maxLevel=4);back,bst,_=cv2.calcOpticalFlowPyrLK(gray,lastgray,nxt,None,winSize=(31,31),maxLevel=4)
   uv=nxt.reshape(-1,2);valid=st.ravel().astype(bool)&bst.ravel().astype(bool)&(np.linalg.norm(back-tracked,axis=2).ravel()<=1.5)&(uv[:,0]>25)&(uv[:,0]<1255)&(uv[:,1]>25)&(uv[:,1]<695)
   if valid.sum()<10:raise RuntimeError('Menos de 10 esquinas fiables; no calibro')
   tracked=nxt[valid];world=world[valid];lastgray=gray;return tracked.reshape(-1,2)
  for index,delta in enumerate(offsets):
   target=goal0+delta;start=time.monotonic();initial=prev.copy();duration=max(2.,1.875*np.max(abs(target-initial))/.10)
   while True:
    now=time.monotonic();_,q=read();guard(q,prev);s,_=min_jerk(min((now-start)/duration,1));command=initial+s*(target-initial);rr=q_to_raw(command,cfg,cal)
    for n in ARM:bus.goal(IDS[n],rr[n])
    prev=command
    if now-start>=duration+1.:break
    time.sleep(.05)
   for shot in range(3):
    im,b=foto('wrist');uv=track(im);raw,q=read();pos,R=kin.fk(q);F=np.eye(4);F[:3,:3]=R;F[:3,3]=pos;guard(q,prev);name=f'{index}_{shot}.jpg';(out/name).write_bytes(b);rows.append(dict(pose=index,role='validation' if index in [2,4,6] else 'fit',world_points=world.tolist(),world_tcp_fk=F.tolist(),pixels=uv.tolist(),image=name));(out/'observaciones.json').write_text(json.dumps(dict(samples=rows),indent=2));time.sleep(.2)
   print('Postura',index,'capturada',flush=True)
  first=rows[0];ok,r,t=cv2.solvePnP(np.array(first['world_points']),np.array(first['pixels']),K,D,flags=cv2.SOLVEPNP_IPPE);Wcam=np.linalg.inv(matriz_pose(r,t));X=np.linalg.inv(Wcam)@np.array(first['world_tcp_fk']);x0=np.r_[cv2.Rodrigues(X[:3,:3])[0].ravel(),X[:3,3]*1000]
  def residual(x,data):
   X=matriz_pose(x[:3],x[3:]/1000);err=[]
   for row in data:
    Cw=X@np.linalg.inv(np.array(row['world_tcp_fk']));uv,_=cv2.projectPoints(np.array(row['world_points']),cv2.Rodrigues(Cw[:3,:3])[0],Cw[:3,3],K,D);err.extend((uv.reshape(-1,2)-row['pixels']).ravel())
   return np.array(err)
  train=[r for r in rows if r['role']=='fit'];validation=[r for r in rows if r['role']=='validation'];fit=least_squares(lambda x:residual(x,train),x0,loss='soft_l1',max_nfev=500,x_scale='jac');X=matriz_pose(fit.x[:3],fit.x[3:]/1000);report=dict(T_camera_tcp=X.tolist(),fit_corner_rms_px=float(np.sqrt(np.mean(residual(fit.x,train)**2)*2)),validation_corner_rms_px=float(np.sqrt(np.mean(residual(fit.x,validation)**2)*2)),reference='Tablero nominal y FK; no validacion fisica independiente',activated=False)
  (out/'extrinseca_candidata.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
 except BaseException as e:
  (out/'error.json').write_text(json.dumps(dict(error=str(e))));raise
 finally:bus.close()

if __name__=='__main__':main()
