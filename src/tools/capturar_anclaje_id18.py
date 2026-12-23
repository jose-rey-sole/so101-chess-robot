"""Muestreo elevado multivista del ID18, sin accionar pinza. --go para mover."""
import argparse,json,sys,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from random_squares import Driver,q_to_raw
from so101_kin import SO101Kin,load_config
from calibrate_zero_readonly import Contact
from controller import min_jerk
from servo_hibrido import foto,PBVS

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--go',action='store_true');a=ap.parse_args()
 cfg=load_config();kin=SO101Kin(cfg=cfg);cal=json.loads(CAL.read_text());bus=Driver(cfg['real_robot']['port']);cp=Contact(kin)
 out=ROOT/'reports/anclaje_id18'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
 pb=PBVS(json.loads((ROOT/'reports/calibracion_magnetico/20261202_215141/pbvs_id18_provisional.json').read_text()));rows=[]
 def read(reg=56):
  raw={n:bus.r2(i,reg) for n,i in IDS.items()}
  if any(v is None for v in raw.values()):raise RuntimeError('Encoders incompletos')
  return raw,to_model(raw,cfg,cal)[:5]
 def guard(q,goal):
  if np.max(abs(q-goal))>np.radians(14):raise RuntimeError('Adelanto >14 grados')
  if cp(q,g)[2]-top<55:raise RuntimeError('Holgura <55 mm')
  for n in ARM:
   if bus.r1(IDS[n],40)!=1:raise RuntimeError('Torque inactivo')
   for fn,lim in [(bus.current_mA,600),(bus.temp,58)]:
    v=fn(IDS[n])
    if v is None:raise RuntimeError('Telemetria incompleta')
    if v>lim and all(x is not None and x>lim for x in [fn(IDS[n]) for _ in range(3)]):raise RuntimeError('Guarda electrica '+n)
 try:
  raw,q0=read();_,goal0=read(42);g=to_model(raw,cfg,cal)[5];top=cfg['board']['top_z_m']*1000;guard(q0,goal0)
  offsets=np.radians([[0,0,0,0,0],[0,0,0,0,8],[0,0,0,0,-8],[0,0,0,4,0],[0,0,0,-4,0],[4,0,0,0,0],[-4,0,0,0,0],[0,0,-4,0,0],[0,-3,0,0,0],[0,0,0,0,0]])
  previous=q0.copy()
  for delta in offsets:
   target=q0+delta;command=goal0+delta
   for s in np.linspace(0,1,35):
    q=previous+s*(target-previous)
    if cp(q,g)[2]-top<58:raise RuntimeError('Plan por debajo de 58 mm')
    q_to_raw(q,cfg,cal)
   if np.any(command<kin.lo+.03) or np.any(command>kin.hi-.03):raise RuntimeError('Objetivos fuera de limites')
   q_to_raw(command,cfg,cal);previous=target
  (out/'plan.json').write_text(json.dumps(dict(raw=raw,goals=read(42)[0],offsets_deg=np.degrees(offsets).tolist(),clearance_min_mm=58,gripper_actuated=False),indent=2));print('PLAN OK',out,flush=True)
  if not a.go:return
  prev=goal0.copy()
  for index,delta in enumerate(offsets):
   target=goal0+delta;start=time.monotonic();initial=prev.copy();duration=max(2.,1.875*np.max(abs(target-initial))/.12)
   while True:
    now=time.monotonic();raw,q=read();guard(q,prev);s,_=min_jerk(min((now-start)/duration,1));command=initial+s*(target-initial);rr=q_to_raw(command,cfg,cal)
    for n in ARM:bus.goal(IDS[n],rr[n])
    prev=command
    if now-start>=duration+1.5:break
    time.sleep(.05)
   shots=[];last=None;deadline=time.monotonic()+5
   while len(shots)<4 and time.monotonic()<deadline:
    raw,qa=read();im,b=foto('fixed');rawb,qb=read();guard(qb,prev)
    if b==last:time.sleep(.1);continue
    last=b
    if np.max(abs(qa-qb))>np.radians(.15):time.sleep(.15);continue
    cs,ids,_=pb.detector.detectMarkers(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    if ids is None or 18 not in ids:time.sleep(.15);continue
    pix=cs[list(ids.flat).index(18)].reshape(4,2)
    if min(np.linalg.norm(pix-np.roll(pix,1,axis=0),axis=1))<16:continue
    p,R=kin.fk((qa+qb)/2);T=np.eye(4);T[:3,:3]=R;T[:3,3]=p
    name=f'pose_{index}_{len(shots)}.jpg';(out/name).write_bytes(b);shots.append(dict(image=name,pixels=pix.tolist(),world_tcp_fk=T.tolist(),raw=rawb));time.sleep(.15)
   if len(shots)<4:raise RuntimeError(f'ID18 no visible estable en postura {index}; no continuo')
   rows.append(dict(pose=index,role='validation' if index in [4,6,8] else 'fit',samples=shots));(out/'observaciones.json').write_text(json.dumps(rows,indent=2));print('Postura',index,'4 muestras',flush=True)
  (out/'completado.json').write_text(json.dumps(dict(completed=True,returned_to_initial_command=True,gripper_actuated=False)))
 except BaseException as e:
  (out/'error.json').write_text(json.dumps(dict(error=str(e))));raise
 finally:bus.close()

if __name__=='__main__':main()
