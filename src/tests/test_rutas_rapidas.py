"""Verificacion offline de los transitos altos y del tramo bajo a velocidad reducida."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'control'))
import ruta
from controller import pose_estable

def test_ruta_alta_reduce_duracion_mantiene_extremos_y_limita_aceleracion():
 S=ruta.forma(ruta.RUTA);_,old=ruta.retemporizar(S,1.5)
 R,T=ruta.preparar(ruta.RUTA,1.8)
 assert T<old*.65
 np.testing.assert_array_equal(R[0],S[0]);np.testing.assert_array_equal(R[-1],S[-1])
 v=np.diff(R,axis=0)*30/ruta.CUENTAS_RAD;a=np.diff(v,axis=0)*30
 assert abs(v).max()<=1.8*1.001 and abs(a).max()<=14.*1.001
 assert ruta.alturas_recorrido(R).min()>100
 # Mismo limite tambien en la vuelta.
 assert np.max(abs(np.diff(R[::-1],axis=0)*30/ruta.CUENTAS_RAD))<=1.8*1.001

def test_regreso_bajo_no_acelera_hasta_superar_80mm(monkeypatch):
 # Una articulacion simula un ascenso desde 40 a 100 mm: el perfil alto
 # puede entrar solo despues de que todo el resto haya superado el umbral.
 S=np.tile(np.arange(5)*100.+1800,(100,1));S[:,0]+=np.linspace(0,500,100)
 height=lambda R:40.+(R[:,0]-1800)*60/500
 monkeypatch.setattr(ruta,'alturas_recorrido',height)
 R,T=ruta.preparar_regreso_alto(S,1.8)
 v=abs(np.diff(R,axis=0)*30/ruta.CUENTAS_RAD)
 low=(height(R[:-1])<80)&(height(R[1:])<80)
 assert np.max(v[low])<=.6*1.001
 assert np.max(v)<=1.8*1.001
 np.testing.assert_array_equal(R[0],S[0]);np.testing.assert_array_equal(R[-1],S[-1])

def test_ruta_totalmente_baja_conserva_velocidad_reducida(monkeypatch):
 S=np.full((30,5),2000.);S[:,0]+=np.linspace(0,100,30)
 monkeypatch.setattr(ruta,'alturas_recorrido',lambda R:np.full(len(R),40.))
 R,T=ruta.preparar_regreso_alto(S,1.8)
 assert np.max(abs(np.diff(R,axis=0))*30/ruta.CUENTAS_RAD)<=.6*1.001

def test_bus_fallback_conserva_las_cinco_ordenes_y_no_toca_pinza():
 calls=[]
 class Fake:
  def goal(self,i,value):calls.append((i,value))
 ids={n:i for i,n in enumerate(ruta.ARM)}
 ruta.enviar_brazo(Fake(),ids,[1000,2000,3000,2500,2100])
 assert calls==list(enumerate([1000,2000,3000,2500,2100]))

def test_asentamiento_visual_termina_solo_con_encoders_estables():
 q=np.zeros(5)
 assert pose_estable([(0.,q),(.04,q),(.09,q)])
 assert not pose_estable([(0.,q),(.04,q)])
 assert not pose_estable([(0.,q),(.01,q),(.02,q)])
 moved=q.copy();moved[2]=np.radians(.2)
 assert not pose_estable([(0.,q),(.04,moved),(.09,q)])
