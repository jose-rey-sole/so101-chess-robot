"""Correccion local cartesiana continua, con altura prioritaria y avance condicionado."""
import time
import numpy as np
from controller import ClosedLoopController,Segment,pose_estable

def mover_local(kin,cfg,read_q,read_goal,send_q,guard,target,log,clock=time.monotonic,sleep=time.sleep):
    q=read_q();p,R=kin.fk(q);target=np.asarray(target,float)
    if np.linalg.norm(target-p)>.006:raise RuntimeError('Movimiento local supera 6 mm')
    ctrl=ClosedLoopController(kin,cfg);previous=read_goal();ctrl.reset(previous)
    ctrl.vmax=.001;ctrl.dqmax=.08;ctrl.kp_p=2.;ctrl.position_weights=np.array([1.,1.,4.])
    duration=max(2.,1.875*np.linalg.norm(target-p)/.002)
    segment=Segment(p,target,R[:,2],R[:,2],R[:,0],duration)
    start=last=clock();trajectory_time=0.;quiet=[];settled=None;last_p=p.copy();filtered_velocity=np.zeros(3)
    while True:
        now=clock();dt=float(np.clip(now-last,.005,.1));last=now
        qm=read_q();measured,rot=kin.fk(qm);guard()
        if np.max(abs(previous-qm))>np.radians(14):raise RuntimeError('Seguimiento supera 14 grados')
        if not min(p[2],target[2])-.0008<=measured[2]<=max(p[2],target[2])+.0008:raise RuntimeError('Altura fuera del corredor local (+/-0.8 mm)')
        if np.linalg.norm(measured[:2]-p[:2])>.005:raise RuntimeError('Desvio lateral >5 mm')
        if np.arccos(np.clip((np.trace(R.T@rot)-1)/2,-1,1))>np.radians(3):raise RuntimeError('Cambio de orientacion >3 grados')
        reference,velocity,z,x=segment.sample(trajectory_time)
        alpha=dt/(.25+dt)
        filtered_velocity=(1-alpha)*filtered_velocity+alpha*(measured-last_p)/dt
        last_p=measured.copy()
        # No adelantar XY mientras el brazo recupera altura: seguir sosteniendo
        # el ultimo objetivo XY con realimentacion, sin acumular avance nuevo.
        scale=1. if abs(measured[2]-reference[2])<=.00025 else 0.
        qc,_=ctrl.step(qm,reference,velocity*scale-.8*filtered_velocity,z,x,dt)
        qc=previous+np.clip(qc-previous,-.12*dt,.12*dt)
        if np.max(abs(qc-qm))>np.radians(14):raise RuntimeError('Orden supera 14 grados de adelanto')
        send_q(qc);ctrl.accept_sent(qc);previous=qc.copy()
        log(dict(t=now-start,tcp_mm=(measured*1000).tolist(),target_mm=(target*1000).tolist(),advance_scale=scale,trajectory_time=trajectory_time))
        quiet.append((now,qm.copy()));quiet=[v for v in quiet if now-v[0]<=.4]
        close=trajectory_time>=duration and np.linalg.norm(measured-target)<=.0005 and abs(measured[2]-target[2])<=.0005 and pose_estable(quiet,min_span=.25,tolerance_deg=.1)
        settled=(now if settled is None else settled) if close else None
        if settled is not None and now-settled>=.4:return measured,rot
        if now-start>duration+15:raise RuntimeError('No estabiliza movimiento local')
        trajectory_time=min(duration,trajectory_time+dt*scale)
        sleep(.04)
