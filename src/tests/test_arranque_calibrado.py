import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'control'))
from arranque_calibrado import leer_arranque

class Driver:
 def __init__(self,values):self.values=iter(values)
 def r2(self,*_):return next(self.values)

def test_descarta_lectura_aislada_corrupta():
 assert leer_arranque(Driver([3080,2870,3081,3080,3080]),{'elbow':1},['elbow'],{'elbow':{'range_min':871,'range_max':3101}})['elbow']==3080

def test_no_permite_interpolar_desde_fuera_del_rango():
 with pytest.raises(RuntimeError,match='No activo motores'):
  leer_arranque(Driver([3110]*5),{'elbow':1},['elbow'],{'elbow':{'range_min':871,'range_max':3101}})

def test_lectura_incompleta_no_se_usa_para_arrancar():
 with pytest.raises(RuntimeError,match='inestable'):
  leer_arranque(Driver([None,None,None,3080,3080]),{'elbow':1},['elbow'],{'elbow':{'range_min':871,'range_max':3101}})
