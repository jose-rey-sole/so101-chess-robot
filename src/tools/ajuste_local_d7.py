"""Ajuste diagnostico unico de 5 mm desde el preagarre de d7. No toca pinza ni calibracion."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'control'))
from so101_kin import SO101Kin,load_config
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from random_squares import Driver,q_to_raw
from controller import ClosedLoopController,Segment
ap=argparse.ArgumentParser();ap.add_argument('--go',action='store_true');a=ap.parse_args()
cfg=load_config();cal=json.loads(CAL.read_text());kin=SO101Kin(cfg=cfg);d=Driver(cfg['real_robot']['port']);active=False
out=ROOT/'reports/diagnostico_d7_20261202'
def read():
 raw={n:d.r2(IDS[n],56) for n in IDS}
 if any(v is None for v in raw.values()):raise RuntimeError('Encoders incompletos')
 return raw,to_model(raw,cfg,cal)[:5]
def guard():
 for n in ARM:
  for method,limit in [(d.current_mA,600),(d.temp,58)]:
   v=method(IDS[n])
   if v is not None and v>limit:
    vals=[method(IDS[n]) for _ in range(3)]
    if all(x is not None and x>limit for x in vals):raise RuntimeError(f'Guarda electrica {n}: {v}')
try:
 raw,q=read();p,R=kin.fk(q)
 if np.linalg.norm(p-np.array([.0026,.1347,.0249]))>.012 or not 2800<raw['gripper']<2950:raise RuntimeError(f'No esta en el preagarre abierto esperado: TCP {p*1000}, gripper {raw["gripper"]}')
 radial=np.r_[p[:2]/np.linalg.norm(p[:2]),0.];target=p+.005*radial
 qt,info=kin.ik_multi(target,R[:,2],R[:,0],q0=q,tries=1,margin=.03)
 if not info['ok'] or np.max(abs(qt-q))>np.radians(8):raise RuntimeError(f'IK no local: {info}')
 seg=Segment(p,target,R[:,2],R[:,2],R[:,0],2.,label='ajuste local 5mm')
 print('TCP inicial mm',np.round(p*1000,2),'objetivo mm',np.round(target*1000,2),'PINZA SIN CAMBIOS',flush=True)
 if a.go:
  guard();ctrl=ClosedLoopController(kin,cfg);ctrl.reset(q);prev=q.copy();start=time.monotonic();last=start;bad=0;active=True
  while True:
   now=time.monotonic();dt=np.clip(now-last,.005,.1);last=now;elapsed=now-start
   _,qm=read();pr,vr,z,x=seg.sample(min(elapsed,seg.T));qc,_=ctrl.step(qm,pr,vr,z,x,dt)
   lead=np.max(abs(qc-qm));bad=bad+1 if lead>np.radians(14) else 0
   if bad>=3:raise RuntimeError('Diferencia orden-medida >14 grados')
   qc=prev+np.clip(qc-prev,-.2*dt,.2*dt);qc=np.clip(qc,kin.lo+.03,kin.hi-.03)
   rr=q_to_raw(qc,cfg,cal)
   for n in ARM:d.goal(IDS[n],rr[n])
   ctrl.accept_sent(qc);prev=qc
   guard()
   if elapsed>=3.:break
   time.sleep(max(0,.04-(time.monotonic()-now)))
  _,qf=read();pf,_=kin.fk(qf)
  result=dict(inicial_mm=(p*1000).tolist(),objetivo_mm=(target*1000).tolist(),final_encoder_mm=(pf*1000).tolist(),desplazamiento_radial_mm=float((pf-p)@radial*1000),error_mm=float(np.linalg.norm(target-pf)*1000),pinza_modificada=False)
  (out/'ajuste_5mm.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
except BaseException:
 if active:
  for n in ARM:
   v=d.r2(IDS[n],56)
   if v is not None:d.goal(IDS[n],v)
 raise
finally:d.close()
