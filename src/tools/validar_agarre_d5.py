"""Ensayo local: centro <=1 mm, descenso, cierre suave y elevacion corta. Solo mueve con --go."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from random_squares import Driver,q_to_raw
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from so101_kin import SO101Kin,load_config
from ganancias_temporales import DEFAULT_PROFILE,REG
from agarre_local import MODELO,LocalIBVS,TemplateFeature
from localize_platform import load_intrinsics
from servo_hibrido import foto
from controller import ClosedLoopController,Segment
from confirmaciones import confirmar_cierre
from pick_place_real import GRIP_ACC,GRIP_SPEED_CLOSE,GRIP_TQ_CLOSE,PRELOAD,g_to_raw

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--go',action='store_true');a=ap.parse_args()
 cfg=load_config();kin=SO101Kin(cfg=cfg);cal=json.loads(CAL.read_text());bus=Driver(cfg['real_robot']['port'])
 out=ROOT/'reports/validacion_agarre_d5'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
 model=json.loads(MODELO.read_text())['pawn_N'];servo=LocalIBVS(model,'pawn','N');ref=model['reference'];K,D,*_=load_intrinsics('wrist');tracker=TemplateFeature(ref,K,D)
 def read(reg=56):
  raw={n:bus.r2(i,reg) for n,i in IDS.items()}
  if any(v is None for v in raw.values()):raise RuntimeError('Lectura incompleta')
  return raw,to_model(raw,cfg,cal)[:5]
 def guard():
  for n,i in IDS.items():
   if bus.r1(i,40)!=1:raise RuntimeError('Torque inactivo: '+n)
   for fn,limit in [(bus.current_mA,450 if n=='gripper' else 600),(bus.temp,58)]:
    v=fn(i)
    if v is None:raise RuntimeError('Telemetria incompleta')
    if v>limit and all(x is not None and x>limit for x in [fn(i) for _ in range(3)]):raise RuntimeError('Guarda electrica: '+n)
 def photos(label):
  for camera in ['fixed','wrist']:
   im,b=foto(camera);(out/f'{label}_{camera}.jpg').write_bytes(b)
 def vertical(target_z,label):
  raw,q=read();p,R=kin.fk(q);target=p.copy();target[2]=target_z
  seg=Segment(p,target,R[:,2],R[:,2],R[:,0],max(3.,1.875*abs(target_z-p[2])/.006))
  qi=q.copy()
  for t in np.linspace(0,seg.T,50):
   pr,_,z,x=seg.sample(t);qi,info=kin.ik(pr,z,x,q0=qi,margin=.03,max_iters=100)
   if not info['ok'] and not (info['pos_err_m']<.0015 and info['ang_err_rad']<np.radians(1)):raise RuntimeError('Recorrido sin IK')
   q_to_raw(qi,cfg,cal)
  _,prev=read(42);ctrl=ClosedLoopController(kin,cfg);ctrl.reset(prev);ctrl.vmax=.006;ctrl.dqmax=.2
  start=last=time.monotonic();trace=[]
  while True:
   now=time.monotonic();dt=float(np.clip(now-last,.005,.1));last=now;raw,q=read();pf,_=kin.fk(q);guard()
   if np.linalg.norm(pf[:2]-p[:2])>.002:raise RuntimeError('Desvio lateral >2 mm; no continuo')
   if pf[2]<min(p[2],target_z)-.002:raise RuntimeError('Altura por debajo del recorrido')
   pr,vr,z,x=seg.sample(min(now-start,seg.T));qc,_=ctrl.step(q,pr,vr,z,x,dt)
   qc=prev+np.clip(qc-prev,-.2*dt,.2*dt)
   if np.max(abs(qc-q))>np.radians(14):raise RuntimeError('Seguimiento >14 grados')
   rr=q_to_raw(qc,cfg,cal)
   for n in ARM:bus.goal(IDS[n],rr[n])
   prev=qc;ctrl.accept_sent(qc);trace.append(dict(t=now-start,tcp_fk_mm=(pf*1000).tolist()))
   (out/f'{label}.json').write_text(json.dumps(trace,indent=2))
   if now-start>seg.T+1 and np.linalg.norm(pf-target)<.001:break
   if now-start>seg.T+8:raise RuntimeError('No alcanza altura de ensayo')
   time.sleep(.04)
  print(label,'TCP mm',pf*1000,flush=True)
 try:
  raw,q=read();p,R=kin.fk(q);guard()
  gains={n:{key:bus.r1(IDS[n],reg) for key,reg in REG.items()} for n in ARM}
  if gains!=json.loads(DEFAULT_PROFILE.read_text()) or gains!=ref['ganancias_servos']:raise RuntimeError('Ganancias distintas de referencia')
  servo.validate_pose(p,R,raw['gripper'])
  errors=[];pixels=[];previous=None;deadline=time.monotonic()+5
  while len(errors)<3 and time.monotonic()<deadline:
   im,b=foto('wrist')
   if b==previous:time.sleep(.15);continue
   previous=b;m=tracker.measure(im);error=servo.error_mm(m,[0,0]);pixels.append([m['u'],m['v']])
   if np.linalg.norm(error)>1:raise RuntimeError(f'Centrado >1 mm ({np.linalg.norm(error):.2f}); pinza abierta')
   errors.append(error.tolist());time.sleep(.2)
  if len(errors)<3 or np.max(np.ptp(pixels,axis=0))>1:raise RuntimeError('Faltan tres imagenes estables')
  (out/'centrado.json').write_text(json.dumps(dict(tolerance_mm=1,errors_mm=errors,ganancias=gains),indent=2));photos('antes')
  print('CENTRADO VALIDADO <=1 mm:',errors,'registro',out,flush=True)
  if not a.go:return
  if not .035<=p[2]<=.041:raise RuntimeError('Altura de inicio fuera de ventana')
  vertical(.0263,'descenso');photos('pre_cierre')
  sid=IDS['gripper'];start=bus.r2(sid,56);target=g_to_raw((8.-.8)/14.4)
  if start is None:raise RuntimeError('Pinza ilegible')
  bus.setup(sid,GRIP_ACC,GRIP_SPEED_CLOSE,GRIP_TQ_CLOSE);bus.goal(sid,target)
  begin=time.monotonic();last=None;still=0;contact=False;closing=[]
  while time.monotonic()-begin<8:
   guard();pos=bus.r2(sid,56)
   if pos is None:raise RuntimeError('Pinza ilegible durante cierre')
   closing.append(dict(t=time.monotonic()-begin,raw=pos,current_mA=bus.current_mA(sid)))
   if abs(pos-target)<15:break
   still=still+1 if last is not None and abs(pos-last)<2 and abs(pos-start)>40 else 0
   if still>=8:contact=True;bus.goal(sid,pos+PRELOAD);break
   last=pos;time.sleep(.08)
  final=bus.r2(sid,56);(out/'cierre.json').write_text(json.dumps(dict(start=start,target=target,final=final,contact=contact,samples=closing),indent=2))
  confirmar_cierre(start,final,target,contact);photos('cerrado')
  print('CONTACTO CONFIRMADO raw',final,'; elevacion corta',flush=True)
  raw,q=read();p,_=kin.fk(q);vertical(p[2]+.015,'elevacion');time.sleep(.5);photos('elevado')
  (out/'resultado.json').write_text(json.dumps(dict(centrado_1mm=True,contacto=True,elevacion_ejecutada=True,retencion_pendiente_revision_visual=True,pinza_abierta=False),indent=2))
  print('ELEVACION COMPLETADA. Revisar fotos de retencion; pinza cerrada, sin transporte ni suelta.',flush=True)
 except BaseException as error:
  (out/'error.json').write_text(json.dumps(dict(error=str(error)),indent=2));raise
 finally:bus.close()

if __name__=='__main__':main()
