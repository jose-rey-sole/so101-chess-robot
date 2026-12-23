"""Retirada vertical local, sin accionar pinza. Solo escribe posiciones con --go."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'control'))
from so101_kin import SO101Kin,load_config
from random_squares import Driver,q_to_raw
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from controller import ClosedLoopController,Segment
from calibrate_zero_readonly import Contact
from chess_board import Board
ap=argparse.ArgumentParser();ap.add_argument('--go',action='store_true');a=ap.parse_args()
cfg=load_config();cal=json.loads(CAL.read_text());kin=SO101Kin(cfg=cfg);d=Driver(cfg['real_robot']['port']);active=False

def read(reg=56):
 r={n:d.r2(i,reg) for n,i in IDS.items()}
 if any(v is None for v in r.values()):raise RuntimeError('Lectura incompleta')
 return to_model(r,cfg,cal)[:5]

def guard():
 for n in ARM:
  if d.r1(IDS[n],40)!=1:raise RuntimeError('Torque no activo: no puedo iniciar retirada')
  for method,limit in [(d.current_mA,600),(d.temp,58)]:
   v=method(IDS[n])
   if v is not None and v>limit and all(x is not None and x>limit for x in [method(IDS[n]) for _ in range(3)]):raise RuntimeError(f'Guarda electrica {n}')
try:
 q=read();p,R=kin.fk(q);cp=Contact(kin);top=Board(cfg,cfg["real_robot"]["plays"]).top_z;low=cp(q,1.6)[2]/1000-top;target=p.copy();target[2]=.060
 if low<.020:raise RuntimeError("Los dedos ya estan a menos de 20 mm; no bajo")
 seg=Segment(p,target,R[:,2],R[:,2],R[:,0],max(3.,1.875*abs(target[2]-p[2])/.012))
 qi=q.copy()
 for t in np.linspace(0,seg.T,50):
  pr,_,z,x=seg.sample(t);qi,info=kin.ik(pr,z,x,q0=qi,margin=.03,max_iters=80)
  if cp(qi,1.6)[2]/1000-top<.018:raise RuntimeError('Recorrido demasiado bajo')
  if not info['ok'] and not (info['pos_err_m']<.0015 and info['ang_err_rad']<np.radians(1)):raise RuntimeError(f'Retirada sin IK a t={t:.2f}: {info}')
 print('Descenso de inspeccion: TCP inicial mm',np.round(p*1000,1),'objetivo',np.round(target*1000,1),'duracion',round(seg.T,1),flush=True)
 if a.go:
  sys.path.insert(0,str(ROOT/'camera_calib'))
  from ganancias_temporales import DEFAULT_PROFILE,REG
  expected=json.loads(DEFAULT_PROFILE.read_text())
  actual={n:{key:d.r1(IDS[n],reg) for key,reg in REG.items()} for n in ARM}
  if actual!=expected:raise RuntimeError('Ganancias distintas de g_piezas.json: no bajo')
  guard();ctrl=ClosedLoopController(kin,cfg);prev=read(42);ctrl.reset(prev);ctrl.vmax=.012;ctrl.dqmax=.3
  start=last=time.monotonic();bad=0;active=True
  while True:
   now=time.monotonic();dt=float(np.clip(now-last,.005,.1));last=now;qm=read();pr,vr,z,x=seg.sample(min(now-start,seg.T));qc,_=ctrl.step(qm,pr,vr,z,x,dt)
   bad=bad+1 if np.max(abs(qc-qm))>np.radians(14) else 0
   if bad>=3:raise RuntimeError('Seguimiento supera 14 grados')
   qc=prev+np.clip(qc-prev,-.3*dt,.3*dt);rr=q_to_raw(qc,cfg,cal)
   for n in ARM:d.goal(IDS[n],rr[n])
   prev=qc;ctrl.accept_sent(qc);guard()
   pf,_=kin.fk(qm)
   if np.linalg.norm(pf[:2]-p[:2])>.005:raise RuntimeError('Desvio horizontal mayor de 5 mm')
   if cp(qm,1.6)[2]/1000-top<.018:raise RuntimeError('Dedos por debajo del margen de 18 mm')
   if pf[2]<target[2]-.003:raise RuntimeError('Descenso excede objetivo')
   if now-start>=seg.T+1. and np.linalg.norm(pf-target)<.0015:break
   if now-start>seg.T+6.:raise RuntimeError('No alcanzo la altura de inspeccion')
   time.sleep(max(0,.04-(time.monotonic()-now)))
  print('Descenso terminado TCP mm:',pf*1000,flush=True)
except BaseException:
 # Mantener ultima orden limitada y torque; no eliminar precarga por gravedad.
 raise
finally:d.close()
