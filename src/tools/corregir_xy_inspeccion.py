"""Paso XY de inspección con la pinza intacta. Usa --go para mover."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from so101_kin import load_config,SO101Kin
from random_squares import Driver,q_to_raw
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from calibrate_zero_readonly import Contact
from controller import ClosedLoopController,Segment,min_jerk,pose_estable
from servo_hibrido import foto
from orientacion_radial import transportar_orientacion

def planificar_pan(kin, q, delta):
    """Proyecta el paso XY sobre el giro de la base y comprueba su altura."""
    p, _ = kin.fk(q)
    tangent = kin.jac(q)[0][:2, 0]
    radius_sq = tangent @ tangent
    if radius_sq < .05**2:
        raise RuntimeError("Radio insuficiente para corregir con el pan")
    target = q.copy()
    target[0] += (delta[:2] @ tangent) / radius_sq
    if not kin.lo[0] + .03 <= target[0] <= kin.hi[0] - .03:
        raise RuntimeError("Paso tangencial fuera del rango del pan")
    path = [q + s * (target - q) for s in np.linspace(0., 1., 25)]
    offsets = np.array([kin.fk(qi)[0] - p for qi in path])
    if np.linalg.norm(offsets[-1, :2] - delta[:2]) > .0005:
        raise RuntimeError("El paso tiene componente radial mayor de 0.5 mm")
    if np.max(np.abs(offsets[:, 2])) > .0001:
        raise RuntimeError("La trayectoria del pan no conserva Z en el modelo")
    return path, offsets[-1]


def seguir_pan(kin, q0, objetivo, previo, leer, enviar, guarda, registrar,
               clock=time.monotonic, sleep=time.sleep):
    """Controla un solo servo y espera asentamiento, con Z vigilada por encoders."""
    inicio = ultimo = clock()
    historial = []
    estable_desde = None
    orden = previo.copy()
    p0, _ = kin.fk(q0)
    destino, _ = kin.fk(objetivo)
    recorrido = objetivo[0] - q0[0]
    while True:
        ahora = clock()
        transcurrido = ahora - inicio
        dt = min(ahora - ultimo, .1)
        ultimo = ahora
        q = leer()
        guarda(q, orden)
        p, _ = kin.fk(q)
        s, ds = min_jerk(transcurrido / 2.)
        error_pan = q0[0] + s * recorrido - q[0]
        error_xy = float(np.linalg.norm(p[:2] - destino[:2]))
        en_objetivo = transcurrido >= 2. and error_xy <= .0006 and abs(p[2] - p0[2]) <= .0005
        historial.append((ahora, q))
        historial = [(t, qi) for t, qi in historial if ahora - t <= .35]
        estable = en_objetivo and pose_estable(historial, min_span=.2, tolerance_deg=.1)
        estable_desde = (ahora if estable_desde is None else estable_desde) if estable else None
        registrar(dict(t=transcurrido, tcp_mm=(p*1000).tolist(), error_xy_mm=error_xy*1000))
        if estable_desde is not None and ahora - estable_desde >= .3:
            return orden
        if transcurrido >= 8.:
            raise RuntimeError("El pan no asentó dentro de la ventana XY/Z")
        if not en_objetivo:
            velocidad = np.clip(ds * recorrido / 2. + 2. * error_pan, -.022, .022)
            orden[0] = np.clip(orden[0] + velocidad * dt,
                              max(kin.lo[0]+.03, q[0]-.025),
                              min(kin.hi[0]-.03, q[0]+.025))
            enviar(orden)
        sleep(.04)


def comprobar_pan(kin, cfg, cal, contact, raw, delta):
    estado = to_model(raw, cfg, cal)
    p, _ = kin.fk(estado[:5])
    if p[2] < .065:
        raise RuntimeError("El ensayo de pan requiere TCP >=65 mm")
    path, previsto = planificar_pan(kin, estado[:5], delta)
    top = cfg['board']['top_z_m'] * 1000
    holgura = min(contact(q, estado[5])[2] - top for q in path)
    if holgura < 42.:
        raise RuntimeError("Holgura insuficiente durante el paso de pan")
    for q in path:
        q_to_raw(q, cfg, cal)
    print('Paso de pan previsto mm', np.round(previsto*1000, 3),
          '| holgura mínima dedos mm', round(holgura, 1), flush=True)
    return path[-1]


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--dx_mm',type=float,required=True)
 ap.add_argument('--dy_mm',type=float,required=True)
 ap.add_argument('--go',action='store_true')
 ap.add_argument('--elevado',action='store_true',help='ensayo separado a TCP>=65 mm; paso <=4 mm, holgura>=40 mm')
 ap.add_argument('--solo_pan',action='store_true',help='paso tangencial de hasta 2 mm con solo el servo de la base')
 ap.add_argument('--desde_captura',type=Path,help='usa los encoders de un JSON de diagnóstico, sin abrir el puerto')
 a=ap.parse_args()
 if a.solo_pan and not a.elevado:ap.error('--solo_pan requiere --elevado')
 if a.desde_captura and (a.go or not a.solo_pan):ap.error('--desde_captura requiere --solo_pan y solo planifica')
 delta=np.array([a.dx_mm,a.dy_mm,0.])/1000
 if not np.isfinite(delta).all() or np.linalg.norm(delta)>(.004 if a.elevado and not a.solo_pan else .002):ap.error('Paso XY excede ventana de inspeccion')
 cfg=load_config();kin=SO101Kin(cfg=cfg);cal=json.loads(CAL.read_text());cp=Contact(kin)
 if a.desde_captura:
  comprobar_pan(kin,cfg,cal,cp,json.loads(a.desde_captura.read_text())['raw'],delta)
  return
 out=ROOT/'reports/pasos_xy'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True);trace=[]
 bus=Driver(cfg['real_robot']['port'])
 def read(reg=56):
  raw={n:bus.r2(i,reg) for n,i in IDS.items()}
  if any(v is None for v in raw.values()):raise RuntimeError('Encoders incompletos')
  return raw,to_model(raw,cfg,cal)[:5]
 def guard(q,command):
  p,_=kin.fk(q)
  z_limit=.0008 if a.solo_pan else (.003 if a.elevado else .0015)
  if abs(p[2]-p0[2])>z_limit:raise RuntimeError('Desvio de altura fuera de ventana')
  if cp(q,g)[2]-top<(40 if a.elevado else 18.5):raise RuntimeError('Holgura dedos insuficiente')
  if np.linalg.norm(p[:2]-p0[:2])>(.006 if a.elevado else .0035):raise RuntimeError('Desplazamiento lateral fuera de ventana')
  if np.max(abs(command-q))>np.radians(14):raise RuntimeError('Seguimiento >14 grados')
  for n in ARM:
   if bus.r1(IDS[n],40)!=1:raise RuntimeError('Torque inactivo')
   for fn,limit in [(bus.current_mA,600),(bus.temp,58)]:
    v=fn(IDS[n])
    if v is None:raise RuntimeError('Telemetria incompleta')
    if v>limit and all(x is not None and x>limit for x in [fn(IDS[n]) for _ in range(3)]):raise RuntimeError('Guarda electrica '+n)
 try:
  raw,q=read();p0,R=kin.fk(q);g=to_model(raw,cfg,cal)[5];top=cfg['board']['top_z_m']*1000;raw_goal,prev=read(42)
  if a.elevado and p0[2]<.065:raise RuntimeError('El modo elevado requiere TCP>=65 mm')
  guard(q,prev)
  if a.solo_pan:
   objetivo=comprobar_pan(kin,cfg,cal,cp,raw,delta)
   if not a.go:return
   print('Solo pan | registro',out,flush=True)
   ultimo_raw_pan=raw_goal['shoulder_pan']
   def enviar_pan(qc):
    nonlocal ultimo_raw_pan
    raw_pan=q_to_raw(qc,cfg,cal)['shoulder_pan']
    if raw_pan!=ultimo_raw_pan:
     bus.goal(IDS['shoulder_pan'],raw_pan)
     ultimo_raw_pan=raw_pan
   orden=seguir_pan(kin,q,objetivo,prev,lambda:read()[1],enviar_pan,guard,trace.append)
   raw,q=read();p,_=kin.fk(q);guard(q,orden)
   report=dict(modo='pan',delta_requested_mm=(delta*1000).tolist(),
               delta_measured_fk_mm=((p-p0)*1000).tolist(),tcp_mm=(p*1000).tolist(),
               max_abs_dz_mm=max(abs(row['tcp_mm'][2]-p0[2]*1000) for row in trace),
               raw=raw,gripper_actuated=False)
   (out/'resultado.json').write_text(json.dumps(report,indent=2))
   print(report,flush=True)
   for camera in ['fixed','wrist']:
    _,jpeg=foto(camera);(out/f'{camera}_final.jpg').write_bytes(jpeg)
   return
  target=p0+delta;Rtarget=transportar_orientacion(p0,target,R);seg=Segment(p0,target,R[:,2],Rtarget[:,2],(R[:,0],Rtarget[:,0]),3.)
  qi=q.copy()
  for t in np.linspace(0,3,25):
   p,_,z,x=seg.sample(t);qi,info=kin.ik(p,z,x,q0=qi,margin=.03,max_iters=100)
   if not info['ok'] and not (info['pos_err_m']<.001 and info['ang_err_rad']<np.radians(1)):raise RuntimeError('Sin IK local')
   q_to_raw(qi,cfg,cal)
   if cp(qi,g)[2]-top<(42 if a.elevado else 19):raise RuntimeError('Plan demasiado bajo')
  print('Paso XY mm',delta*1000,'altura TCP mm',p0[2]*1000,'registro',out,flush=True)
  if not a.go:return
  ctrl=ClosedLoopController(kin,cfg);ctrl.reset(prev);ctrl.vmax=.003;ctrl.dqmax=.12;start=last=time.monotonic();quiet_since=None
  while True:
   now=time.monotonic();dt=float(np.clip(now-last,.005,.1));last=now;raw,q=read();guard(q,prev);p,Rm=kin.fk(q);pr,vr,z,x=seg.sample(min(now-start,3.));command,_=ctrl.step(q,pr,vr,z,x,dt);command=prev+np.clip(command-prev,-.12*dt,.12*dt)
   if np.max(abs(command-q))>np.radians(14):raise RuntimeError('Adelanto de orden >14 grados')
   rr=q_to_raw(command,cfg,cal)
   for n in ARM:bus.goal(IDS[n],rr[n])
   prev=command;ctrl.accept_sent(command);trace.append(dict(t=now-start,tcp_mm=(p*1000).tolist()));(out/'movimiento.json').write_text(json.dumps(trace,indent=2))
   close=now-start>3.5 and np.linalg.norm(p-target)<.0008;quiet_since=(now if quiet_since is None else quiet_since) if close else None
   if quiet_since is not None and now-quiet_since>.4:break
   if now-start>9:raise RuntimeError('No estabiliza correccion local')
   time.sleep(.04)
  time.sleep(.4);raw,q=read();p,_=kin.fk(q);guard(q,prev)
  for camera in ['fixed','wrist']:
   im,b=foto(camera);(out/f'{camera}_final.jpg').write_bytes(b)
  report=dict(delta_requested_mm=(delta*1000).tolist(),delta_measured_fk_mm=((p-p0)*1000).tolist(),tcp_mm=(p*1000).tolist(),raw=raw,gripper_actuated=False);(out/'resultado.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
 except BaseException as e:
  (out/'error.json').write_text(json.dumps(dict(error=str(e))));raise
 finally:
  bus.close()
  if a.solo_pan and trace:
   (out/'movimiento.json').write_text(json.dumps(trace,indent=2))

if __name__=='__main__':main()
