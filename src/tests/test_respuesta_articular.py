"""La repetibilidad requiere excursiones reales, no solo encoders inmoviles."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from resumir_respuesta_articular import summarize

def report(tmp_path,pre,end,trials=3):
    rows=[]
    for i in range(trials):
        for stage,value in [(f'pre_{i}',pre),(f'fin_{i}',end)]:
            for j in range(4):rows.append(dict(stage='shoulder_lift_'+stage,t=len(rows)*.4,raw={'shoulder_lift':value},camera=None))
    (tmp_path/'muestras.json').write_text(json.dumps(rows))
    summarize(tmp_path)
    return json.loads((tmp_path/'repetibilidad.json').read_text())['shoulder_lift']

def test_encoder_quieto_no_demuestra_repetibilidad(tmp_path):
    r=report(tmp_path,1800,1800)
    assert r['endpoint_spread_raw']==0 and not r['valid_excursions']

def test_tres_llegadas_con_movimiento_en_sentido_correcto(tmp_path):
    assert report(tmp_path,1810,1800)['valid_excursions']

def test_sentido_incorrecto_o_prueba_incompleta_no_validan(tmp_path):
    assert not report(tmp_path,1790,1800)['valid_excursions']
    assert not report(tmp_path,1810,1800,trials=2)['valid_excursions']
