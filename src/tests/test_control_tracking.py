"""Regresion de saturacion externa y seguimiento; sin bus serie ni camaras."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'control'))
from controller import ClosedLoopController, TrackingClock, Segment

class LinearKin:
    lo=np.full(5,-3.); hi=np.full(5,3.)
    cfg={'control':{'closed_loop':{'kp_pos':5.,'kp_ori':1.,'max_cart_speed':2.,'max_joint_speed':2.,'damping':.01},'ik':{'w_approach':1.,'w_roll':1.}}}
    def fk(self,q):return np.array(q[:3]),np.eye(3)
    def jac(self,q):return np.eye(3,5),np.zeros((3,5))

def run(antiwindup, adaptive=False, blocked=False):
    c=ClosedLoopController(LinearKin());q=np.zeros(5);sent=q.copy();c.reset(q)
    clock=TrackingClock(1.,np.radians(14));seg=Segment([0,0,0],[.6,0,0],[0,0,1],[0,0,1],None,1.)
    saturated=False;maxlead=0.;bad=0
    for k in range(2000):
        dt=.02
        t,scale=clock.advance(dt,np.max(abs(sent-q)),saturated) if adaptive else (min(k*dt,1.),1.)
        p,v,z,x=seg.sample(t)
        requested,_=c.step(q,p,v*scale,z,x,dt)
        lead=np.max(abs(requested-q));maxlead=max(maxlead,lead)
        bad=bad+1 if lead>np.radians(14) else 0
        if bad>=3:return False,maxlead,k*dt
        saturated=bool(np.any(abs(requested-sent)>.55*dt))
        sent=sent+np.clip(requested-sent,-.55*dt,.55*dt)
        if antiwindup:c.accept_sent(sent)
        if not blocked:q+=.25*(sent-q)
        if t>=1. and np.max(abs(q[:3]-seg.p1))<.003:return True,maxlead,k*dt
    return False,maxlead,40.

def test_saturation_reproduces_old_abort_and_corrected_loop_finishes():
    assert not run(False)[0]
    ok,lead,duration=run(True,True)
    assert ok and lead<np.radians(14) and duration<8.

def test_real_block_still_triggers_original_lead_guard():
    ok,lead,duration=run(True,True,blocked=True)
    assert not ok and lead>np.radians(14) and duration<8.

def test_clock_keeps_full_speed_when_tracking_and_recovers_after_saturation():
    c=TrackingClock(20.,np.radians(14))
    for _ in range(100):c.advance(.02,0,False)
    assert np.isclose(c.t,2.) and c.scale==1.
    for _ in range(15):c.advance(.02,np.radians(9),True)
    assert .1<=c.scale<.5
    for _ in range(100):c.advance(.02,0,False)
    assert c.scale==1.

def test_accepted_command_is_copied_after_external_limit():
    c=ClosedLoopController(LinearKin());sent=np.ones(5)*.1;c.accept_sent(sent);sent[:]=2
    assert np.allclose(c.q_cmd,.1)
