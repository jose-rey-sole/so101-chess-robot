#!/usr/bin/env python3
"""Diagnostico local, pinza intacta. Solo actua con --go. No cambia ganancias ni EEPROM."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'control'),str(ROOT/'camera_calib')]
from so101_kin import SO101Kin,load_config
from random_squares import Driver,q_to_raw
from mirror_raw_readonly import IDS,ARM,CAL,to_model
from controller import min_jerk
from servo_hibrido import foto,PBVS
from ganancias_temporales import DEFAULT_PROFILE


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--go',action='store_true')
    ap.add_argument('--solo_elevar',action='store_true')
    ap.add_argument('--pulse_raw',type=int,choices=[4,8,12,36],default=4)
    ap.add_argument('--repetir_sentido',action='store_true',help='tres llegadas al mismo objetivo desde el mismo sentido, en postura ya elevada')
    ap.add_argument('--joints',choices=['both','shoulder_lift','elbow_flex'],default='both')
    ap.add_argument('--elbow_center_raw',type=int,help='objetivo central del codo para ensayo elevado; maximo 24 cuentas del objetivo actual')
    ap.add_argument('--ganancias',type=Path,default=DEFAULT_PROFILE,help='perfil por servo; por defecto g_piezas.json, restaurado al salir')
    ap.add_argument('--mantener_ganancias',action='store_true',help='mantener perfil activo solo si el ensayo termina completo')
    a=ap.parse_args()
    cfg=load_config();kin=SO101Kin(cfg=cfg);cal=json.loads(CAL.read_text())
    out=ROOT/'reports/respuesta_articular'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True)
    bus=Driver(cfg['real_robot']['port']);records=[];began=time.monotonic();gains=None;completed=False
    pb=PBVS(json.loads((ROOT/'reports/calibracion_magnetico/20261202_215141/pbvs_id18_provisional.json').read_text()))
    last_image=0.;latest=None
    def read(reg=56):
        raw={n:bus.r2(i,reg) for n,i in IDS.items()}
        if any(v is None for v in raw.values()):raise RuntimeError('Lectura de encoder incompleta')
        return raw,to_model(raw,cfg,cal)[:5]
    def guard(q,command,p_start=None):
        if np.max(abs(q-command))>np.radians(14):raise RuntimeError('Seguimiento supera 14 grados')
        p,_=kin.fk(q)
        if p_start is not None:
            if p[2]<p_start[2]-.002:raise RuntimeError('Descenso durante retirada')
            if np.linalg.norm(p[:2]-p_start[:2])>.005:raise RuntimeError('Desvio lateral de retirada >5 mm')
        for n in ARM:
            i=IDS[n]
            if bus.r1(i,40)!=1:raise RuntimeError(f'Torque inactivo: {n}')
            for fn,limit in [(bus.current_mA,600),(bus.temp,58)]:
                value=fn(i)
                if value is None:raise RuntimeError(f'Telemetria incompleta: {n}')
                if value>limit and all((v is not None and v>limit) for v in [fn(i) for _ in range(3)]):raise RuntimeError(f'Guarda electrica {n}')
        return p
    def capture(stage,raw,q,command):
        nonlocal last_image,latest
        now=time.monotonic();camera=None
        if now-last_image>=.35:
            last_image=now
            try:
                im,b=foto('fixed')
                if b!=latest:
                    latest=b;T=pb.medir_marca(im)
                    if T is not None:camera=dict(marca_en_camara_mm=(T[:3,3]*1000).tolist(),r_marca_en_camara=T[:3,:3].tolist())
                    (out/f'{stage}.jpg').write_bytes(b)
            except (OSError,RuntimeError) as error:camera=dict(error=str(error))
        p,_=kin.fk(q)
        records.append(dict(t=now-began,stage=stage,raw=raw,q_deg=np.degrees(q).tolist(),command_deg=np.degrees(command).tolist(),tcp_fk_mm=(p*1000).tolist(),camera=camera))
        (out/'muestras.json').write_text(json.dumps(records,indent=2))
    def write(command):
        if np.any(command<kin.lo+.03) or np.any(command>kin.hi-.03):raise RuntimeError('Objetivo fuera de limites')
        rr=q_to_raw(command,cfg,cal)
        for n in ARM:bus.goal(IDS[n],rr[n])
        return to_model({**raw0,**rr},cfg,cal)[:5]
    try:
        raw0,q0=read();g0,qg0=read(42);p0,R0=kin.fk(q0)
        if raw0['gripper']<2750 or raw0['gripper']>3000:raise RuntimeError('Se requiere pinza abierta')
        guard(q0,qg0)
        selected=ARM[1:3] if a.joints=='both' else [a.joints]
        if a.elbow_center_raw is not None:
            if not a.repetir_sentido or abs(a.elbow_center_raw-g0['elbow_flex'])>24:raise RuntimeError('Centro del codo fuera de ventana de ensayo de 24 cuentas')
        if a.repetir_sentido and p0[2]<.075:raise RuntimeError('La repetibilidad requiere postura ya elevada de al menos 75 mm')
        target=p0.copy();target[2]=max(p0[2],.09)
        if a.repetir_sentido:target=p0.copy()
        if a.pulse_raw==36 and not a.repetir_sentido:raise RuntimeError('36 cuentas solo para prueba de repetibilidad elevada')
        for joint,side in [('shoulder_lift',1),('elbow_flex',-1)]:
            if joint not in selected:continue
            for s in np.linspace(0,1,25):
                rr=g0.copy()
                if a.elbow_center_raw is not None:rr['elbow_flex']=a.elbow_center_raw
                rr[joint]+=round(side*a.pulse_raw*s)
                qcmd=to_model(rr,cfg,cal)[:5];q_to_raw(qcmd,cfg,cal)
                pp,_=kin.fk(q0+qcmd-qg0)
                if a.repetir_sentido and (pp[2]<.075 or np.linalg.norm(pp[:2]-p0[:2])>.010):raise RuntimeError('Excursion prevista fuera de zona elevada')
        qt,info=kin.ik(target,R0[:,2],R0[:,0],q0=q0,margin=.03,max_iters=200)
        if not info['ok']:raise RuntimeError(f'Elevacion sin IK: {info}')
        # Trasladar la orden sostenida por el mismo incremento que la IK medida.
        # Conserva la precarga existente, sin integrar errores mientras el servo responde.
        delta=qt-q0;end=qg0+delta
        duration=max(6.,1.875*np.max(abs(delta))/.09)
        for s in np.linspace(0,1,100):
            q=q0+s*delta;p,_=kin.fk(q)
            if p[2]<p0[2]-.001 or np.linalg.norm(p[:2]-p0[:2])>.003:raise RuntimeError('La elevacion articular no conserva corredor vertical')
            q_to_raw(qg0+s*delta,cfg,cal)
            if np.any(qg0+s*delta<kin.lo+.03) or np.any(qg0+s*delta>kin.hi-.03):raise RuntimeError('Elevacion fuera de margenes')
        (out/'plan.json').write_text(json.dumps(dict(raw_inicio=raw0,goals_inicio=g0,target_mm=(target*1000).tolist(),duration_s=duration,delta_deg=np.degrees(delta).tolist(),pulse_raw=a.pulse_raw,modo='solo encoder y pose relativa de marca; PBVS absoluto provisional'),indent=2))
        print('Registro:',out,'\nElevacion TCP mm:',p0*1000,'->',target*1000,'duracion',duration,flush=True)
        if not a.go:return
        start=time.monotonic();sent=qg0.copy()
        while True:
            now=time.monotonic();raw,q=read();guard(q,sent,p0)
            s,_=min_jerk(min((now-start)/duration,1.));sent=write(qg0+s*delta)
            capture('elevacion',raw,q,sent)
            if now-start>=duration+2.:break
            time.sleep(.05)
        raw,q=read();p=guard(q,sent,p0)
        print('Altura tras elevacion:',p[2]*1000,flush=True)
        if p[2]<.075:raise RuntimeError('No alcanzo 75 mm; no hago pulsos')
        if a.solo_elevar:return
        if a.ganancias:
            from ganancias_temporales import GananciasTemporales
            gains=GananciasTemporales(bus,IDS,json.loads(a.ganancias.read_text()))
            (out/'ganancias_originales.json').write_text(json.dumps({f'{sid}:{reg}':v for (sid,reg),v in gains.original.items()},indent=2))
            gains.apply()
            (out/'ganancias_ensayo.json').write_bytes(a.ganancias.read_bytes())
            print('Ganancias temporales aplicadas:',gains.profile,flush=True)
            start=time.monotonic()
            while time.monotonic()-start<2.:
                raw,q=read();p=guard(q,sent)
                if p[2]<.070 or np.linalg.norm(p[:2]-target[:2])>.012:raise RuntimeError('Fuera de zona tras cambio de ganancias')
                capture('ganancias',raw,q,sent);time.sleep(.05)
        baseline_raw,baseline=read(42)
        if a.elbow_center_raw is not None:baseline_raw['elbow_flex']=a.elbow_center_raw
        # Cada orden permanece fija tres segundos: no hay lazo integral externo.
        for joint in ('shoulder_lift','elbow_flex'):
            if joint not in selected:continue
            sequence=[('base',0),(f'mas{a.pulse_raw}',a.pulse_raw),('retorno1',0),(f'menos{a.pulse_raw}',-a.pulse_raw),('retorno2',0)]
            if a.repetir_sentido:
                side=1 if joint=='shoulder_lift' else -1
                sequence=[('base',0)]+[(f'{label}_{trial}',offset) for trial in range(3) for label,offset in [('pre',side*a.pulse_raw),('fin',0)]]
            for label,offset in sequence:
                stage=f'{joint}_{label}';rr=baseline_raw.copy();rr[joint]+=offset
                command=to_model(rr,cfg,cal)[:5];q_to_raw(command,cfg,cal)
                if np.any(command<kin.lo+.03) or np.any(command>kin.hi-.03):raise RuntimeError('Pulso fuera de limites')
                raw,q=read();p=guard(q,command)
                if p[2]<.075:raise RuntimeError('Altura insuficiente para pulso')
                # Primero comprobar camara, antes de cambiar objetivo.
                deadline=time.monotonic()+3.;seen=0;previous_frame=None
                while time.monotonic()<deadline and seen<2:
                    im,b=foto('fixed')
                    if b!=previous_frame:
                        previous_frame=b;seen=seen+1 if pb.medir_marca(im) is not None else 0
                    time.sleep(.1)
                if seen<2:raise RuntimeError('No veo ID18 estable; no inicio siguiente pulso')
                print('Pulso:',stage,'objetivo raw',rr[joint],flush=True)
                bus.goal(IDS[joint],rr[joint]);start=time.monotonic()
                while time.monotonic()-start<3.:
                    raw,q=read();p=guard(q,command)
                    if p[2]<.070 or np.linalg.norm(p[:2]-target[:2])>.012:raise RuntimeError('Movimiento fuera de zona de diagnostico')
                    capture(stage,raw,q,command);time.sleep(.05)
        (out/'completado.json').write_text(json.dumps(dict(completed=True,gripper_moved=False,returned_to_test_baseline_command=True,baseline_raw=baseline_raw),indent=2))
        completed=True
        print('DIAGNOSTICO COMPLETO: objetivo central del ensayo restaurado, pinza intacta.',flush=True)
    except BaseException as error:
        (out/'error.json').write_text(json.dumps(dict(error=str(error),tipo=type(error).__name__),indent=2))
        # No resetear objetivos a encoder ni apagar torque al salir.
        raise
    finally:
        try:
            if gains is not None and a.mantener_ganancias and completed:
                for name,g in gains.profile.items():
                    for key,reg in {'P':21,'D':22,'I':23}.items():
                        if bus.r1(IDS[name],reg)!=g[key]:raise RuntimeError('Perfil activo no coincide al terminar')
                (out/'ganancias_activas.json').write_text(json.dumps(gains.profile,indent=2))
                print('Perfil por servo permanece activo; respaldo original guardado.',flush=True)
            elif gains is not None:
                gains.restore()
                (out/'ganancias_restauradas.json').write_text(json.dumps(dict(verificado=True)))
                print('Ganancias originales restauradas y verificadas.',flush=True)
        finally:bus.close()


if __name__=='__main__':main()
