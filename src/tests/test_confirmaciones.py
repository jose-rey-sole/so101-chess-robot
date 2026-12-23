import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'control'))
from confirmaciones import confirmar_cierre,confirmar_tablero

def test_contacto_antes_del_limite_aceptado():confirmar_cierre(2866,3295,3456,True)
@pytest.mark.parametrize('final,contact',[(3451,False),(3451,True),(3295,False),(None,True),(2867,True)])
def test_cierre_vacio_sin_contacto_o_lectura_rechazado(final,contact):
 with pytest.raises(RuntimeError,match='grasp_failed'):confirmar_cierre(2866,final,3456,contact)

def test_no_confirma_tablero_con_una_sola_imagen_o_una_pieza_que_falta():
 for repeated,observed in [(True,{'d4':'N'}),(False,{'d4':None})]:
  t=[0.];i=[0]
  def capture():i[0]+=1;return observed,('same' if repeated else str(i[0]))
  with pytest.raises(RuntimeError,match='no actualizo FEN'):
   confirmar_tablero({'d4':'N'},capture,lambda im:im,timeout_s=1.,clock=lambda:t[0],sleep=lambda dt:t.__setitem__(0,t[0]+dt))

def test_tablero_final_exige_tres_imagenes_y_color_correcto():
 t=[0.];i=[0];images=[{'d4':None},{'d4':'B'},{'d4':'N'},{'d4':'N'},{'d4':'N'}]
 def capture():im=images[i[0]];i[0]+=1;return im,str(i[0])
 result=confirmar_tablero({'d4':'N'},capture,lambda im:im,clock=lambda:t[0],sleep=lambda dt:t.__setitem__(0,t[0]+dt))
 assert i[0]==5 and result=={'d4':'N'}
