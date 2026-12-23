import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'control'))
from movimiento_local import mover_local

class Kin:
    lo=np.full(5,-3.);hi=np.full(5,3.)
    cfg={'control':{'closed_loop':{'kp_pos':8.,'kp_ori':6.,'max_cart_speed':.25,'max_joint_speed':1.5,'damping':.03},'ik':{'w_approach':.4,'w_roll':.15}}}
    J=np.array([[.2,0,0,0,0],[0,.2,.1,0,0],[0,.1,-.1,.05,0]])
    def fk(self,q):return self.J@q+np.array([0,.2,.038]),np.eye(3)
    def jac(self,q):return self.J,np.zeros((3,5))

def test_lazo_continuo_sostiene_altura_con_respuestas_articulares_distintas():
    k=Kin();q=np.zeros(5);bias=np.array([.004,-.005,.006,0,0]);goal=bias.copy();now=[0.];rows=[]
    def sleep(dt):
        nonlocal q
        q+=(goal-bias-q)*np.minimum(1.,dt/np.array([.12,.2,.4,.2,.1]));now[0]+=dt
    def send(value):goal[:]=value
    target=k.fk(q)[0]+[.001,-.001,0]
    p,_=mover_local(k,k.cfg,lambda:q.copy(),lambda:goal.copy(),send,lambda:None,target,rows.append,clock=lambda:now[0],sleep=sleep)
    assert np.linalg.norm(p-target)<=.0005
    assert max(abs(r['tcp_mm'][2]-38) for r in rows)<.8
    assert all(np.max(abs(goal-q))<np.radians(14) for _ in [0])

def test_lectura_fuera_de_corredor_para_antes_de_escribir():
    k=Kin();calls=[0];sent=[]
    def read():
        calls[0]+=1;q=np.zeros(5)
        if calls[0]>1:q[3]=-.04
        return q
    with pytest.raises(RuntimeError,match='Altura fuera'):
        mover_local(k,k.cfg,read,lambda:np.zeros(5),sent.append,lambda:None,np.array([.001,.2,.038]),lambda _:None)
    assert not sent
