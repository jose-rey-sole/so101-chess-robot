"""Captura ChArUco quieto para hand-eye. Hoja 6x8, casilla30mm, marcador22mm. --go mueve brazo."""
import argparse,json,sys,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from so101_kin import SO101Kin,load_config
from random_squares import Driver,q_to_raw
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from calibrate_zero_readonly import Contact
from ganancias_temporales import GananciasTemporales,DEFAULT_PROFILE
from servo_hibrido import foto
from controller import min_jerk

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--go',action='store_true');ap.add_argument('--resume',type=Path);ap.add_argument('--pan_only',action='store_true',help='verificacion ida/vuelta de base, sin ajustar hand-eye');a=ap.parse_args()
 cfg=load_config();kin=SO101Kin(cfg=cfg);cal=json.loads(CAL.read_text());bus=Driver(cfg['real_robot']['port']);cp=Contact(kin);gains=None
 out=a.resume or ROOT/'reports/handeye_charuco_nuevo'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=True)
 board=cv2.aruco.CharucoBoard((6,8),.030,.022,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100));det=cv2.aruco.CharucoDetector(board);rows=[]
 def read(reg=56):
  raw={n:bus.r2(i,reg) for n,i in IDS.items()}
  if any(v is None for v in raw.values()):raise RuntimeError('Encoders incompletos')
  return raw,to_model(raw,cfg,cal)[:5]
 def guard(q,goal):
  if cp(q,g)[2]-cfg['board']['top_z_m']*1000<55:raise RuntimeError('Holgura <55 mm')
  if np.max(abs(goal-q))>np.radians(14):raise RuntimeError('Seguimiento >14 grados')
  for n in ARM:
   i=IDS[n]
   if bus.r1(i,40)!=1:raise RuntimeError('Torque inactivo')
   for fn,limit in [(bus.current_mA,600),(bus.temp,58)]:
    v=fn(i)
    if v is None:raise RuntimeError('Telemetria incompleta')
    if v>limit and all(x is not None and x>limit for x in [fn(i) for _ in range(3)]):raise RuntimeError('Guarda electrica '+n)
 try:
  raw,q0=read();_,goal0=read(42);q_actual=q0.copy();g=to_model(raw,cfg,cal)[5];guard(q0,goal0)
  offsets=np.radians([[0,0,0,0,0],[0,0,0,0,12],[0,0,0,0,-12],[0,0,0,-6,0],[0,0,0,-12,0],[6,0,0,0,0],[-6,0,0,0,0],[0,0,6,0,0],[0,0,-6,0,0],[0,-5,0,0,0],[0,0,0,-6,8],[0,0,0,0,0]])
  if a.pan_only:offsets=np.radians([[v,0,0,0,0] for v in [0,4,0,-4,0,4,0,-4,0]])
  if a.resume:
   saved=json.loads((out/'plan.json').read_text());q0=to_model(saved['raw'],cfg,cal)[:5];goal0=to_model(saved['goals'],cfg,cal)[:5];rows=json.loads((out/'observaciones.json').read_text())
  previous=q_actual.copy()
  for delta in offsets[len(rows):]:
   for s in np.linspace(0,1,40):
    qq=previous+s*(q0+delta-previous)
    if cp(qq,g)[2]-cfg['board']['top_z_m']*1000<60:raise RuntimeError('Plan por debajo de 60 mm')
    q_to_raw(qq,cfg,cal)
   command=goal0+delta;q_to_raw(command,cfg,cal)
   if np.any(command<kin.lo+.03) or np.any(command>kin.hi-.03):raise RuntimeError('Objetivos fuera de margen articular')
   previous=q0+delta
  if not a.resume:(out/'plan.json').write_text(json.dumps(dict(raw=raw,goals=read(42)[0],offsets_deg=np.degrees(offsets).tolist(),pattern=dict(cols=6,rows=8,square_mm=30,marker_mm=22,scale_confirmed_by_user=True),pinza_accionada=False),indent=2))
  print('PLAN OK',out,flush=True)
  if not a.go:return
  gains=GananciasTemporales(bus,IDS,json.loads(DEFAULT_PROFILE.read_text()));(out/'ganancias_originales.json').write_text(json.dumps({f'{i}:{r}':v for (i,r),v in gains.original.items()}));gains.apply()
  # Referenciar la trayectoria desde las ordenes sostenidas, conservando precarga.
  _,prev=read(42)
  for index,delta in list(enumerate(offsets))[len(rows):]:
   target=goal0+delta;initial=prev.copy();start=time.monotonic();duration=max(2.5,1.875*np.max(abs(target-initial))/.12)
   while True:
    now=time.monotonic();raw,q=read();guard(q,prev);s,_=min_jerk(min((now-start)/duration,1));command=initial+s*(target-initial);rr=q_to_raw(command,cfg,cal)
    for n in ARM:bus.goal(IDS[n],rr[n])
    prev=command
    if now-start>=duration+1.5:break
    time.sleep(.05)
   samples=[];last=None;deadline=time.monotonic()+6
   while len(samples)<3 and time.monotonic()<deadline:
    rawa,qa=read();im,jpeg=foto('wrist');rawb,qb=read();guard(qb,prev)
    if jpeg==last:time.sleep(.1);continue
    last=jpeg
    if np.max(abs(qa-qb))>np.radians(.15):time.sleep(.1);continue
    cc,ci,mc,mi=det.detectBoard(im)
    if cc is not None and len(cc)>=6:
     obj,uv=board.matchImagePoints(cc,ci);kind='charuco_intersections'
    elif mi is not None and len(mi)>=5:
     # Esquinas identificadas por codigo del mismo patron: no depender de
     # intersecciones ocultas cuando aun hay muchos marcadores visibles.
     lookup={int(mid):j for j,mid in enumerate(board.getIds().ravel())};obj=np.concatenate([board.getObjPoints()[lookup[int(mid)]] for mid in mi.ravel()]);uv=np.concatenate(mc).reshape(-1,2);kind='identified_marker_corners'
     from localize_platform import load_intrinsics
     K,D,*_=load_intrinsics('wrist');ok,rv,tv=cv2.solvePnP(obj,uv,K,D,flags=cv2.SOLVEPNP_IPPE)
     if not ok:continue
     rv,tv=cv2.solvePnPRefineLM(obj,uv,K,D,rv,tv)
     pr,_=cv2.projectPoints(obj,rv,tv,K,D);errors=np.linalg.norm(pr.reshape(-1,2)-uv.reshape(-1,2),axis=1)
     if np.sqrt(np.mean(errors**2))>2. or errors.max()>4.:time.sleep(.15);continue
    else:time.sleep(.15);continue
    p,R=kin.fk((qa+qb)/2);F=np.eye(4);F[:3,:3]=R;F[:3,3]=p
    name=f'wrist_{index}_{len(samples)}.jpg';(out/name).write_bytes(jpeg);samples.append(dict(image=name,raw=rawb,world_tcp_fk=F.tolist(),object_points_m=obj.reshape(-1,3).tolist(),image_points_px=uv.reshape(-1,2).tolist(),charuco_ids=ci.ravel().tolist() if ci is not None else [],features=kind));time.sleep(.2)
   if len(samples)<3:raise RuntimeError(f'No hay tres capturas ChArUco fiables en postura {index}')
   fixed,b=foto('fixed');(out/f'fixed_{index}.jpg').write_bytes(b)
   rows.append(dict(pose=index,role='validation' if index in [2,5,8] else 'fit',samples=samples));(out/'observaciones.json').write_text(json.dumps(rows,indent=2));print('Postura',index,'esquinas',[len(s['charuco_ids']) for s in samples],flush=True)
  (out/'completado.json').write_text(json.dumps(dict(completed=True,initial_command_restored=True,pinza_accionada=False)))
 except BaseException as e:
  (out/'error.json').write_text(json.dumps(dict(error=str(e))));raise
 finally:
  try:
   if gains is not None:gains.restore();print('Ganancias anteriores restauradas.',flush=True)
  finally:bus.close()

if __name__=='__main__':main()
