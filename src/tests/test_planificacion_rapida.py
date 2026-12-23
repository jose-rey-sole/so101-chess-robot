"""La optimizacion de factibilidad no modifica la seleccion de postura del IK normal."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'control'))
from so101_kin import SO101Kin

def test_factibilidad_puede_parar_antes_pero_ik_normal_busca_mas_cercana():
 class Fake:
  ik_multi=SO101Kin.ik_multi
  q_ref=np.ones(5);lo=np.full(5,-3.);hi=np.full(5,3.)
  def __init__(self):self.calls=0
  def ik(self,*a,**kw):
   self.calls+=1
   return np.full(5,1. if self.calls==1 else .1),{'ok':True}
 f=Fake();q,_=f.ik_multi([0,0,0],q0=np.zeros(5),tries=2,first_success=True)
 assert f.calls==1 and np.all(q==1.)
 f=Fake();q,_=f.ik_multi([0,0,0],q0=np.zeros(5),tries=2)
 assert f.calls==4 and np.all(q==.1)
