"""Comparacion ABBA de perfiles historicos, en zona elevada; no toca la pinza."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from random_squares import Driver,q_to_raw
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from so101_kin import SO101Kin,load_config
from ganancias_temporales import GananciasTemporales,DEFAULT_PROFILE
from controller import ClosedLoopController,Segment
from servo_hibrido import foto
from agarre_local import TemplateFeature
from centrado import detectar
from localize_platform import load_intrinsics

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--go',action='store_true');ap.add_argument('--calibrar_altura',action='store_true',help='solo I0, XYZ cerca de 55 mm; captura derivadas sin validar centro');ap.add_argument('--verificar_altura',action='store_true',help='ensayo independiente Z +/-1 mm sin calibrar');a=ap.parse_args()
 if a.verificar_altura:a.calibrar_altura=True
 cfg=load_config();kin=SO101Kin(cfg=cfg);cal=json.loads(CAL.read_text());bus=Driver(cfg['real_robot']['port'])
 out=ROOT/'reports/comparacion_cartesiana'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
 profiles={'I0':json.loads(DEFAULT_PROFILE.read_text()),'I1':json.loads((ROOT/'reports/precision/tuning/confirm/ganancias_recomendadas.json').read_text())}
 rows=[];summaries=[];gains=None;tracker=None
 def read(reg=56):
  raw={n:bus.r2(i,reg) for n,i in IDS.items()}
  if any(v is None for v in raw.values()):raise RuntimeError('Lectura incompleta')
  return raw,to_model(raw,cfg,cal)[:5]
 def guard(q,goal):
  p,_=kin.fk(q)
  zmin,zmax=(.050,.065) if a.calibrar_altura else (.075,.105)
  if not zmin<=p[2]<=zmax or np.linalg.norm(p-anchor)>.006:raise RuntimeError('Fuera de zona cartesiana de ensayo')
  if np.max(abs(q-goal))>np.radians(14):raise RuntimeError('Adelanto >14 grados')
  for n in ARM:
   sid=IDS[n]
   if bus.r1(sid,40)!=1:raise RuntimeError('Torque inactivo')
   for fn,limit in [(bus.current_mA,600),(bus.temp,58)]:
    v=fn(sid)
    if v is None:raise RuntimeError('Telemetria incompleta')
    if v>limit and all(x is not None and x>limit for x in [fn(sid) for _ in range(3)]):raise RuntimeError('Guarda electrica '+n)
  return p
 def photo(label):
  for camera in ['fixed','wrist']:
   im,b=foto(camera);(out/f'{label}_{camera}.jpg').write_bytes(b)
 try:
  raw,q0=read();anchor,R=kin.fk(q0);_,initial_goals=read(42)
  lo,hi=(.054,.058) if a.calibrar_altura else (.085,.100)
  if not lo<=anchor[2]<=hi or not 2750<=raw['gripper']<=3000:raise RuntimeError('Postura inicial o apertura fuera de ventana')
  guard(q0,initial_goals)
  offsets=np.array([[0,0,0],[2,0,0],[0,0,0],[0,2,0],[0,0,0],[0,0,2],[0,0,0]],float)/1000
  if a.calibrar_altura:offsets=np.array([[0,0,0],[2,0,0],[0,0,0],[-2,0,0],[0,0,0],[0,2,0],[0,0,0],[0,-2,0],[0,0,0],[0,0,2],[0,0,0],[0,0,-2],[0,0,0]],float)/1000
  if a.verificar_altura:offsets=np.array([[0,0,0],[0,0,1],[0,0,0],[0,0,-1],[0,0,0]],float)/1000
  order=['I0'] if a.calibrar_altura else ['I0','I1','I1','I0']
  for offset in offsets:
   qt,info=kin.ik(anchor+offset,R[:,2],R[:,0],q0=q0,margin=.03,max_iters=100)
   if not info['ok'] and not (info['pos_err_m']<.001 and info['ang_err_rad']<np.radians(1)):raise RuntimeError(f'Sin IK para ensayo: {info}')
   q_to_raw(qt,cfg,cal)
  (out/'plan.json').write_text(json.dumps(dict(anchor_mm=(anchor*1000).tolist(),profiles=profiles,orden=order,offsets_mm=(offsets*1000).tolist(),goal_raw_initial=read(42)[0],centro_fisico_validado=False),indent=2))
  print('Registro:',out,'ancla TCP mm:',anchor*1000,flush=True)
  photo('inicio')
  if not a.go:return
  for trial,name in enumerate(order):
   gains=GananciasTemporales(bus,IDS,profiles[name]);gains.apply()
   print('ENSAYO',trial,name,flush=True)
   _,previous=read(42);ctrl=ClosedLoopController(kin,cfg);ctrl.reset(previous);ctrl.vmax=.006;ctrl.dqmax=.2
   trial_rows=[]
   for index,offset in enumerate(offsets):
    _,q=read();start_p,_=kin.fk(q);target=anchor+offset
    seg=Segment(start_p,target,R[:,2],R[:,2],R[:,0],2.5)
    start=last=time.monotonic()
    while True:
     now=time.monotonic();dt=float(np.clip(now-last,.005,.1));last=now;raw,q=read();p=guard(q,previous)
     pr,vr,z,x=seg.sample(min(now-start,seg.T));command,_=ctrl.step(q,pr,vr,z,x,dt)
     command=previous+np.clip(command-previous,-.2*dt,.2*dt)
     if np.max(abs(command-q))>np.radians(14):raise RuntimeError('Orden >14 grados')
     rr=q_to_raw(command,cfg,cal)
     for n in ARM:bus.goal(IDS[n],rr[n])
     previous=command.copy();ctrl.accept_sent(command)
     row=dict(trial=trial,profile=name,segment=index,t=now-start,tcp_mm=(p*1000).tolist(),ref_mm=(pr*1000).tolist(),target_mm=(target*1000).tolist(),error_mm=((p-pr)*1000).tolist(),raw=raw)
     rows.append(row);trial_rows.append(row)
     if now-start>=seg.T+1.5:break
     time.sleep(.04)
    (out/'muestras.json').write_text(json.dumps(rows,indent=2))
    photo(f'{trial}_{name}_{index}')
    # Captura sincronizada en reposo, con posiciones antes y despues del JPEG.
    # La derivada visual usa estas medidas reales, no el objetivo del tramo.
    if a.calibrar_altura:
     snapshots=[];last_jpeg=None;deadline=time.monotonic()+8.;time.sleep(.7)
     while len(snapshots)<3 and time.monotonic()<deadline:
      raw_before,q_before=read();im,jpeg=foto('wrist');raw_after,q_after=read()
      if jpeg==last_jpeg:time.sleep(.15);continue
      last_jpeg=jpeg;p_before,R_before=kin.fk(q_before);p_after,R_after=kin.fk(q_after)
      guard(q_after,previous)
      if np.linalg.norm(p_after-p_before)>.00015:snapshots=[];time.sleep(.15);continue
      if tracker is None:
       K,D,*_=load_intrinsics('wrist');det=detectar(im,'N',pieza='pawn')
       if det is None:raise RuntimeError('No veo el peon para comprobar reposo visual')
       template,tracker=TemplateFeature.create(im,det,K,D)
      measure=tracker.measure(im)
      if snapshots:
       uv=np.array([[s['measure']['u'],s['measure']['v']] for s in snapshots]+[[measure['u'],measure['v']]])
       positions=np.array([s['tcp_mm'] for s in snapshots]+[((p_before+p_after)*500).tolist()])
       if np.max(np.ptp(uv,axis=0))>1. or np.max(np.ptp(positions,axis=0))>.2:snapshots=[]
      shot=len(snapshots);(out/f'muestra_{index}_{shot}.jpg').write_bytes(jpeg)
      snapshots.append(dict(segment=index,image=f'muestra_{index}_{shot}.jpg',tcp_mm=((p_before+p_after)*500).tolist(),R=R_after.tolist(),raw_before=raw_before,raw_after=raw_after,measure=measure))
      time.sleep(.15)
     if len(snapshots)<3:raise RuntimeError('No hay tres capturas sincronizadas estables')
     (out/f'muestra_{index}.json').write_text(json.dumps(snapshots,indent=2))
    print('Tramo completado',trial,index,flush=True)
   errors=np.array([r['error_mm'] for r in trial_rows]);tails=[r for r in trial_rows if r['t']>=3.5]
   summary=dict(trial=trial,profile=name,rmse_mm=float(np.sqrt(np.mean(np.sum(errors**2,axis=1)))),z_rmse_mm=float(np.sqrt(np.mean(errors[:,2]**2))),tail_error_max_mm=float(max(np.linalg.norm(np.array(r['tcp_mm'])-r['target_mm']) for r in tails)))
   summaries.append(summary);(out/'resumen.json').write_text(json.dumps(summaries,indent=2));print(summary,flush=True)
   gains.restore();gains=None
  (out/'completado.json').write_text(json.dumps(dict(completed=True,profiles_restored=True,pinza_accionada=False),indent=2))
 except BaseException as error:
  (out/'error.json').write_text(json.dumps(dict(error=str(error)),indent=2))
  (out/'muestras.json').write_text(json.dumps(rows,indent=2));raise
 finally:
  try:
   if gains is not None:gains.restore()
  finally:bus.close()

if __name__=='__main__':main()
