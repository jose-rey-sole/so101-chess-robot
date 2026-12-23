"""Salida directa sin giro prematuro, con rampas y sin PLAY de ida."""
import sys,json
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'control'))
from aproximacion_directa import altura_minima_preagarre,plan_directo,fase_confirmada,plan_regreso_directo
from so101_kin import SO101Kin,load_config
from mirror_raw_readonly import ARM,CAL,to_model
from calibrate_zero_readonly import Contact
from chess_board import Board
from tasks import plan_pick_place

def test_preagarre_distingue_margen_nominal_de_altura_medida():
 assert altura_minima_preagarre(52., planificado=True) == 54.
 assert 52. < altura_minima_preagarre(52.) < 53.8
 assert altura_minima_preagarre(38.) == 40.


@pytest.mark.parametrize('src,dst',[('c7','c5'),('e7','e6'),('a7','a6'),('h7','h6')])
def test_elevar_pan_fijo_luego_girar_y_acercar_sin_sobresaltos(src,dst):
 cfg=load_config();kin=SO101Kin(cfg=cfg);cp=Contact(kin);board=Board(cfg,'black')
 raw=json.loads((ROOT/'reports/rutas/park_play_alto.json').read_text())['raw'][0]
 q=to_model({**dict(zip(ARM,raw)),'gripper':2830},cfg,json.loads(CAL.read_text()))[:5];p,R=kin.fk(q)
 S,_=plan_pick_place(kin,board,cfg,board.square_center(src)[:2],board.square_center(dst)[:2],.039,p,R[:,2],q0=q,margin=.04,extra_h=.028,closing_mode='tangential',z_grasp=.0263,vertical_hover=True)
 hover=next(s for s in S if s.label=='a hover origen').q1
 parts,info=plan_directo(q,hover,kin,cp,board.top_z,1.6)
 assert [s.label for s in parts]==['elevar antes de girar','giro alto','a hover origen']
 up,turn,approach=parts
 assert up.q0[0]==up.q1[0] and up.q0[4]==up.q1[4]
 np.testing.assert_array_equal(turn.q0,up.q1)
 np.testing.assert_array_equal(turn.q0[1:4],turn.q1[1:4])
 assert approach.q0[0]==approach.q1[0]
 np.testing.assert_array_equal(approach.q1,hover)
 assert info['min_turn_height_mm']>=150
 rapidos, datos_rapidos=plan_directo(q,hover,kin,cp,board.top_z,1.6,salida_rapida=True)
 assert datos_rapidos['seconds'] < info['seconds']
 assert datos_rapidos['min_turn_height_mm'] >= 150
 assert [s.max_rate for s in rapidos] == [4.2,4.2,3.2]
 np.testing.assert_array_equal(rapidos[-1].q1,hover)
 for seg in parts:
  ts=np.linspace(0,seg.T,501);qs=np.array([seg.sample_q(t) for t in ts]);dt=ts[1]-ts[0]
  v=np.diff(qs,axis=0)/dt;acc=np.diff(v,axis=0)/dt
  assert abs(v).max()<=3.2*1.001 and abs(acc).max()<=14.*1.001
  assert np.max(abs(seg.sample_q(0)-seg.q0))<1e-12
  assert np.max(abs(seg.sample_q(seg.T)-seg.q1))<1e-12
  settled=[(0.,seg.q1),(.05,seg.q1),(.11,seg.q1)]
  assert fase_confirmada(seg,seg.q1,cp,board.top_z,settled)
 # La fase siguiente no se habilita por tiempo si la elevacion no termino.
 assert not fase_confirmada(up,q,cp,board.top_z,[(0.,q),(.05,q),(.11,q)])
 subir, girar, bajar = plan_regreso_directo(hover, q, kin, cp, board.top_z, 1.6)
 assert subir.q0[0] == subir.q1[0] and bajar.q0[0] == bajar.q1[0]
 np.testing.assert_array_equal(girar.q0, subir.q1)
 np.testing.assert_array_equal(girar.q0[1:4], girar.q1[1:4])
 np.testing.assert_array_equal(girar.q1, bajar.q0)
 np.testing.assert_array_equal(bajar.q1, q)


def test_campana_no_pasa_por_play_antes_de_ejecutar(monkeypatch,tmp_path):
 import campana
 (tmp_path/'reports/phase5_handeye').mkdir(parents=True)
 (tmp_path/'reports/centrado').mkdir(parents=True)
 (tmp_path/'reports/phase5_handeye/comp_destino_vs_recal.json').write_text(json.dumps({'c7':[-14.92,-6.27],'c5':[-12.67,-8.08]}))
 (tmp_path/'reports/centrado/modelo.json').write_text(json.dumps({'alturas_ref_mm':{'pawn':0}}))
 monkeypatch.setattr(campana,'ROOT',tmp_path);monkeypatch.setattr(campana,'BASE',campana.BASE.copy())
 monkeypatch.setattr(campana,'PERFIL',{})
 monkeypatch.setattr(campana,'NIVEL_LEGADO',1)
 calls=[]
 monkeypatch.setattr(campana,'guardar_foto_fija',lambda _:tmp_path/'foto.jpg')
 def run(args,log):calls.append(('ejecutar',args));return 0,'ETAPAS COMPLETADAS'
 monkeypatch.setattr(campana,'run',run)
 monkeypatch.setattr(campana,'ruta',lambda name:calls.append(('ruta',name)))
 monkeypatch.setattr(sys,'argv',['campana','c7','c5','--rapido','--negras','--vecinos','--mejorado','--via_play','--arco_continuo','--vision_hibrida',str(tmp_path)])
 campana.main()
 assert calls[0][0]=='ejecutar' and '--salida_directa_park' in calls[0][1]
 assert calls[1:]==[('ruta','play'),('ruta','park')]


def test_reloj_directo_se_adapta_a_motor_que_no_sigue_3_2_rad_s():
 from aproximacion_directa import DirectSegment,limitar_referencia
 from controller import TrackingClock
 q=np.zeros(5);goal=q.copy();goal[2]=1.
 seg=DirectSegment(q,goal,'elevar antes de girar',True)
 clock=TrackingClock(seg.T,np.radians(14));sent=q.copy();peak=0.;time=0.
 for _ in range(1000):
  previous=clock.t
  clock.advance(.02,np.max(abs(sent-q)),False)
  limitar_referencia(seg,clock,q,previous)
  sent=seg.sample_q(clock.t)
  peak=max(peak,float(np.max(abs(sent-q))))
  q+=np.clip(sent-q,-.6*.02,.6*.02)  # motor mucho mas lento que el techo configurado
  time+=.02
  if clock.t>=seg.T and np.max(abs(q-goal))<.01:break
 else:raise AssertionError('No converge con motor lento')
 assert peak<np.radians(14) and time>seg.T


def test_margen_suave_extra_solo_en_elevacion_y_giro():
 from aproximacion_directa import DirectSegment,limitar_referencia
 from controller import TrackingClock
 q=np.zeros(5);target=q.copy();target[0]=np.radians(8.5)
 for label,expected_stop in [('elevar antes de girar',False),('giro alto',False),('a hover origen',True)]:
  seg=DirectSegment(q,target,label,True);clock=TrackingClock(seg.T,np.radians(14));clock.t=seg.T
  assert limitar_referencia(seg,clock,q,0.)==expected_stop


@pytest.mark.parametrize("usar_reticula", [True, False])
def test_preagarre_e7_planifica_sin_comparar_con_mallas_vecinas(monkeypatch, capsys, usar_reticula):
    import pick_place_real
    from holgura_descenso import HolguraDescenso

    referencia = ROOT / "reports/vision_hibrida/tablero_imantado_a24y4dpc/ibvs_reticula.json"
    ruta = json.loads((ROOT / "reports/rutas/park_play_alto.json").read_text())
    park = dict(zip(ruta["juntas"], ruta["raw"][0]), gripper=2747)
    vecinos = {"d7": "pawn", "f7": "pawn", "d8": "queen", "e8": "king", "f8": "bishop"}
    def comprobar_vecinos(*args, **kwargs):
        raise AssertionError("La jugada consultó la separación CAD de una pieza vecina")

    monkeypatch.setattr(HolguraDescenso, "__init__", comprobar_vecinos)
    opciones_ibvs = ["--ibvs_reticula_modelo", str(referencia)] if usar_reticula else []
    monkeypatch.setattr(sys, "argv", [
        "pick_place_real", "e7", "e5", "--pose", json.dumps(park),
        "--centrar_casilla", "--comp_mm", "-13", "-11.6", "--salida_directa_park",
        *opciones_ibvs,
        "--apertura_descenso_mm", "23", "--ocupacion", json.dumps(vecinos),
    ])
    pick_place_real.main()
    assert "PLAN OK" in capsys.readouterr().out


@pytest.mark.parametrize("pieza,color", [("pawn", "N"), ("knight", "N"), ("pawn", "B")])
def test_partida_imantada_usa_reticula_por_defecto(monkeypatch, tmp_path, pieza, color):
    import campana

    rutas = tmp_path / "reports/rutas"
    rutas.mkdir(parents=True)
    origen = ROOT / "reports/rutas/park_play_alto.json"
    (rutas / origen.name).write_text(origen.read_text())
    referencia = tmp_path / "tablero"
    referencia.mkdir()
    calibracion = referencia / "ibvs_reticula.json"
    calibracion.write_text("{}")
    (referencia / "ibvs_peon_c5.json").write_text("{}")

    llamadas = []

    def planificar(args, log):
        llamadas.append(args)
        return 0, "PLAN OK"

    monkeypatch.setattr(campana, "ROOT", tmp_path)
    monkeypatch.setattr(campana, "BASE", campana.BASE.copy())
    monkeypatch.setattr(campana, "run", planificar)
    monkeypatch.setattr(sys, "argv", [
        "campana", "c5", "c4", "--pieza", pieza, "--color_pieza", color,
        "--centrar_casilla", "--via_play", "--vision_hibrida", str(referencia), "--solo_simular",
    ])
    campana.main()
    assert len(llamadas) == 1
    args = llamadas[0]
    assert args[args.index("--ibvs_reticula_modelo") + 1] == str(calibracion)
    assert "--ibvs_peon_modelo" not in args
