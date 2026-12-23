#!/usr/bin/env python3
"""Mide Jacobiano local con pinza abierta desde un preagarre centrado validado por el operador.
Sin --go solo lee pose/imagen. --go --referencia_validada: muestreo +/-1 mm, dos ejes.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from agarre_local import ajustar,ajustar_con_altura,base_local,MODELO,TemplateFeature
from localize_platform import load_intrinsics
from servo_hibrido import foto
from centrado import detectar
from so101_kin import load_config,SO101Kin
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from random_squares import Driver,q_to_raw
from pick_place_real import PIECE_W
from ganancias_temporales import DEFAULT_PROFILE,REG


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--piece',default='pawn');ap.add_argument('--color',choices=['N','B'],default='N')
    ap.add_argument('--go',action='store_true');ap.add_argument('--referencia_validada',action='store_true')
    ap.add_argument('--referencia_guardada',type=Path,help='carpeta de referencia centrada validada anteriormente')
    ap.add_argument('--validar_recentrado',action='store_true',help='probar el modelo existente desde un desfase de 1 mm por eje, sin cerrar')
    ap.add_argument('--recuperar_altura',action='store_true',help='recuperacion exclusivamente vertical de hasta 6 mm hacia arriba, sin calibrar')
    ap.add_argument('--sin_desfase',action='store_true',help='validar recentrado desde el desfase actual, sin introducir otro')
    ap.add_argument('--ganancias',type=Path,default=DEFAULT_PROFILE,help='perfil que debe estar activo antes de mover; no se modifica desde un preagarre bajo')
    ap.add_argument('--con_altura',action='store_true',help='calibracion candidata XYZ con muestras adicionales en Z; no activa el modelo')
    a=ap.parse_args()
    if a.go and not a.referencia_validada:ap.error('Primero centrar visualmente los pads sobre la pieza y validar la referencia')
    if a.validar_recentrado and not (a.go and a.referencia_guardada):ap.error('La validacion requiere --go y --referencia_guardada')
    if a.recuperar_altura and (not a.go or not a.referencia_guardada or a.validar_recentrado):ap.error('Recuperacion requiere --go y referencia, sin recentrado')
    if a.sin_desfase and not a.validar_recentrado:ap.error('--sin_desfase requiere --validar_recentrado')
    cfg=load_config();cal=json.loads(CAL.read_text());kin=SO101Kin(cfg=cfg);d=Driver(cfg['real_robot']['port'])
    out=ROOT/'reports/centrado'/('local_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True)
    moved=False;previous=None;tracker=None;last_image=None
    K,D,*_=load_intrinsics("wrist")
    def read():
        raw={n:d.r2(i,56) for n,i in IDS.items()}
        if any(x is None for x in raw.values()):raise RuntimeError('Encoders incompletos')
        return raw,to_model(raw,cfg,cal)[:5]
    def guard():
        for n in ARM:
            if d.r1(IDS[n],40)!=1:raise RuntimeError('El brazo debe estar sosteniendo con torque')
            for method,limit in [(d.current_mA,600),(d.temp,58)]:
                v=method(IDS[n])
                if v is not None and v>limit:
                    if all((x is not None and x>limit) for x in [method(IDS[n]) for _ in range(3)]):raise RuntimeError(f'Guarda electrica {n}')
    def snapshot(label):
        nonlocal previous,last_image
        deadline=time.monotonic()+3.;values=[];last_area=None;all_values=[]
        while time.monotonic()<deadline:
            im,jpeg=foto('wrist')
            if jpeg==previous:time.sleep(.08);continue
            previous=jpeg
            last_image=im
            m=tracker.measure(im) if tracker is not None else detectar(im,a.color,pieza=a.piece)
            if m is None:raise RuntimeError('No veo la pieza limpiamente; no calibro')
            values.append([m['u'],m['v']]);all_values.append(values[-1]);values=values[-3:];last_area=m['area']
            if len(values)==3 and np.max(np.ptp(values,axis=0))<=1.:break
            time.sleep(.12)
        (out/f'{label}_lecturas.json').write_text(json.dumps(all_values))
        if len(values)<3 or np.max(np.ptp(values,axis=0))>1.:raise RuntimeError('Imagen repetida o deteccion inestable')
        cv2.imwrite(str(out/f'{label}.jpg'),im)
        return np.median(values,axis=0),last_area
    try:
        raw,q0=read();p0,R0=kin.fk(q0);basis=base_local(p0)
        actual_gains={name:{key:d.r1(IDS[name],reg) for key,reg in REG.items()} for name in ARM}
        if any(v is None for g in actual_gains.values() for v in g.values()):raise RuntimeError('No puedo leer ganancias actuales')
        expected_gains=json.loads(a.ganancias.read_text())
        if a.go and actual_gains!=expected_gains:raise RuntimeError('Aplicar primero el perfil de ganancias en postura elevada; no lo cambio junto al peon')
        if not .015<p0[2]<.065:raise RuntimeError('Se requiere preagarre bajo, junto a una pieza con pinza abierta')
        gap=.8+14.4*(3917.8-raw['gripper'])*2*np.pi/4096
        if a.piece not in PIECE_W or not PIECE_W[a.piece]+2 <= gap <= PIECE_W[a.piece]+10:
            raise RuntimeError('La pinza debe estar abierta con margen de 2 a 10 mm sobre el ancho de la pieza')
        if a.referencia_guardada:
            ref=json.loads((a.referencia_guardada/'referencia.json').read_text())
            if not ref.get('operator_validated'):raise RuntimeError('Referencia guardada no validada')
            if a.go and ref.get('ganancias_servos')!=actual_gains:raise RuntimeError('Referencia medida con ganancias distintas o desconocidas; volver a validar el centro fisico')
            saved_p=np.array(ref['tcp_mm'])/1000
            recovering=a.recuperar_altura and 0 <= saved_p[2]-p0[2] <= .006 and np.linalg.norm(saved_p[:2]-p0[:2])<=.004
            if (np.linalg.norm(saved_p-p0)>.004 and not recovering) or abs(raw['gripper']-ref['gripper_raw'])>20:raise RuntimeError('Demasiado lejos de referencia guardada')
            p0=saved_p;basis=base_local(p0);R0=basis@np.array(ref['R_local'])
            im=cv2.imread(str(a.referencia_guardada/'referencia.jpg'))
            if 'patch_gray' in ref:
                tracker=TemplateFeature(ref,K,D)
            else:
                template_ref,tracker=TemplateFeature.create(im,dict(u=ref['uv'][0],v=ref['uv'][1],area=ref['area']),K,D)
                ref.update(template_ref)
            cv2.imwrite(str(out/'referencia.jpg'),im)
        else:
            uv0,area=snapshot('referencia')
            template_ref,tracker=TemplateFeature.create(last_image,dict(u=uv0[0],v=uv0[1],area=area),K,D)
            ref=dict(z_mm=float(p0[2]*1000),gripper_raw=raw['gripper'],R_local=(basis.T@R0).tolist(),tcp_mm=(p0*1000).tolist(),operator_validated=a.referencia_validada,ganancias_servos=actual_gains,**template_ref)
        area=ref['area']
        (out/'referencia.json').write_text(json.dumps(ref,indent=2))
        print('Referencia:',json.dumps({k:v for k,v in ref.items() if k!='patch_gray'}),flush=True)
        if not a.go:print('Solo lectura. No se ha movido el robot ni guardado modelo activo.');return
        # Comprobar recorrido articular local antes de escribir posiciones.
        offsets=[[0,0,0],[1,0,0],[-1,0,0],[0,0,0],[0,1,0],[0,-1,0],[0,0,0]]
        if a.con_altura:offsets.extend([[0,0,1.5],[0,0,-1.5],[0,0,0]])
        if a.validar_recentrado:offsets.append([1,1,0])
        for xyz in offsets:
            qt,info=kin.ik_multi(p0+basis@np.array(xyz)/1000,R0[:,2],R0[:,0],q0=q0,tries=1,margin=.03)
            if not info['ok'] or np.max(abs(qt-q0))>np.radians(5):raise RuntimeError('Muestreo fuera del alcance local')
            if a.con_altura:
                from calibrate_zero_readonly import Contact
                if Contact(kin)(qt,(3917.8-raw['gripper'])*2*np.pi/4096)[2]<18.3:raise RuntimeError('Muestreo XYZ por debajo de 18 mm sobre tablero')
        guard();samples=[]
        def move(target,visual_step=False):
            nonlocal moved
            from movimiento_local import mover_local
            trace=[]
            def read_q():return read()[1]
            def read_goal():
                goals={n:d.r2(i,42) for n,i in IDS.items()}
                if any(v is None for v in goals.values()):raise RuntimeError('Objetivos incompletos')
                return to_model(goals,cfg,cal)[:5]
            def send_q(q):
                nonlocal moved
                rr=q_to_raw(q,cfg,cal)
                for n in ARM:d.goal(IDS[n],rr[n])
                moved=True
            def log(row):
                trace.append(row);(out/'movimiento_actual.json').write_text(json.dumps(trace,indent=2))
            mover_local(kin,cfg,read_q,read_goal,send_q,guard,target,log)
        if a.recuperar_altura:
            _,qq=read();pp,rot=kin.fk(qq)
            target=pp.copy();target[2]=p0[2]
            if not -.002<=target[2]-pp[2]<=.006:raise RuntimeError('Recuperacion vertical fuera de -2..6 mm')
            R0=rot
            move(target)
            print('ALTURA RECUPERADA: pinza abierta, sin desplazamiento lateral intencionado.',flush=True)
            return
        if a.validar_recentrado:
            from agarre_local import LocalIBVS,centrar
            model=json.loads(MODELO.read_text())[f'{a.piece}_{a.color}']
            servo=LocalIBVS(model,a.piece,a.color)
            if model['reference'] != ref:raise RuntimeError('El modelo no corresponde a esta referencia')
            servo.validate_pose(p0,R0,raw['gripper'])
            # Recuperar primero la referencia, sin arrastrar un error de altura previo.
            if not a.sin_desfase:
                move(p0.copy())
                move(p0+basis[:,:2]@np.array([1.,1.])/1000)
            events=[];count=0
            def observe():
                nonlocal count
                uv,ar=snapshot(f'validacion_{count}');count+=1
                rr,qq=read();pp,rot=kin.fk(qq)
                servo.validate_pose(pp,rot,rr['gripper'])
                return dict(u=float(uv[0]),v=float(uv[1]),area=ar,height_mm=float(pp[2]*1000)),(basis.T@(pp-p0)*1000)[:2]
            def correct(delta):
                _,qq=read();pp,_=kin.fk(qq)
                target=pp+basis[:,:2]@np.asarray(delta)/1000
                target[2]=p0[2]
                if np.linalg.norm(target-p0)>.004:raise RuntimeError('Fuera de ventana de prueba de 4 mm')
                move(target,visual_step=True)
            def log(event):
                events.append(event);print('IBVS:',json.dumps(event),flush=True)
                (out/'validacion.json').write_text(json.dumps(dict(events=events,gripper_closed=False),indent=2))
            result=centrar(servo,observe,correct,log,tolerance_mm=.5,timeout_s=90.)
            (out/'resultado_validacion.json').write_text(json.dumps(result,indent=2))
            print('RECENTRADO VALIDADO:',json.dumps(result),'Pinza abierta. Modelo sin cambios.',flush=True)
            return
        for i,xyz in enumerate(offsets):
            if i or a.referencia_guardada:move(p0+basis@np.array(xyz)/1000)
            uv,ar=snapshot(f'muestra_{i}');raw,q=read();p,R=kin.fk(q)
            if abs(raw['gripper']-ref['gripper_raw'])>20 or not .65<ar/area<1.5:raise RuntimeError('Cambio de apertura o pieza')
            actual=basis.T@(p-p0)*1000
            samples.append(dict(xy_mm=actual[:2].tolist(),xyz_mm=actual.tolist(),uv=uv.tolist()))
            (out/'muestras.json').write_text(json.dumps(dict(reference=ref,samples=samples),indent=2))
        if a.con_altura:
            model=ajustar_con_altura(samples,ref,a.piece,a.color)
            (out/'modelo_xyz_candidato.json').write_text(json.dumps(model,indent=2))
            print('CANDIDATO XYZ guardado; falta validar recentrado independiente. Modelo activo sin cambios.',flush=True)
            return
        model=ajustar(samples,ref,a.piece,a.color)
        # No sustituir modelos de otras piezas/colores.
        all_models=json.loads(MODELO.read_text()) if MODELO.exists() else {}
        all_models[f'{a.piece}_{a.color}']=model
        if MODELO.exists():(out/'modelo_anterior.json').write_bytes(MODELO.read_bytes())
        tmp=MODELO.with_suffix('.tmp');tmp.write_text(json.dumps(all_models,indent=2));tmp.replace(MODELO)
        print(f'CALIBRADO: {MODELO}, residuo maximo {model["residual_max_mm"]:.2f} mm. Pinza abierta; regreso al punto inicial.')
    except BaseException:
        # Conservar el ultimo objetivo limitado: copiar los encoders elimina
        # la precarga que sostiene el brazo contra gravedad y provoca caida.
        # No enviar mas movimientos ni desactivar torque al fallar.
        raise
    finally:d.close()

if __name__=='__main__':main()
