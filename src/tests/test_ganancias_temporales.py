import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'control'))
from ganancias_temporales import GananciasTemporales

class Bus:
    def __init__(self):self.values={(3,55):1,(3,21):16,(3,22):32,(3,23):0};self.writes=[];self.fail=False
    def r1(self,sid,reg):return self.values.get((sid,reg))
    def w1(self,sid,reg,value):
        self.writes.append((sid,reg,value))
        if self.fail and reg==22:self.fail=False;raise RuntimeError('fallo simulado')
        self.values[sid,reg]=value

def profile():return {'elbow_flex':dict(P=32,D=32,I=0)}

def test_restauracion_verificada_y_bloqueo_intacto():
    b=Bus();g=GananciasTemporales(b,{'elbow_flex':3},profile());g.apply();assert b.r1(3,21)==32
    g.restore();assert b.r1(3,21)==16
    assert all(reg in (21,22,23) for _,reg,_ in b.writes)

def test_fallo_parcial_restaura_originales():
    b=Bus();g=GananciasTemporales(b,{'elbow_flex':3},profile());b.fail=True
    with pytest.raises(RuntimeError):g.apply()
    assert b.r1(3,21)==16 and b.r1(3,22)==32

def test_sin_originales_o_bloqueo_no_hay_escritura():
    b=Bus();b.values[3,55]=0
    with pytest.raises(RuntimeError):GananciasTemporales(b,{'elbow_flex':3},profile())
    assert not b.writes
