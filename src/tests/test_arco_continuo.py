"""Pruebas del arco en el punto de entrada del planificador, con pose grabada."""
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import chess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "control"))
from arco_continuo import ArcoContinuo, traslado_por_fases
import jugar


POSE_PLAY = dict(shoulder_pan=2058, shoulder_lift=1881, elbow_flex=1974,
                 wrist_flex=3086, wrist_roll=2061, gripper=2750)


@pytest.mark.parametrize("signo_destino", [1, -1])
def test_arco_vertical_en_extremos_y_sin_paradas_intermedias(signo_destino):
    z, x = np.array([0, 0, -1]), np.array([1, 0, 0])
    origen, destino = np.array([0.02, 0.22, 0.027]), np.array([0.05, 0.25, 0.0275])
    agarre = SimpleNamespace(p1=origen, z1=z, x_des=x)
    suelta = SimpleNamespace(p0=destino, z0=z, x_des=signo_destino * x)
    arco = ArcoContinuo(agarre, suelta, 0.095, 6.0)
    np.testing.assert_allclose(arco.sample(0)[0], origen)
    np.testing.assert_allclose(arco.sample(arco.T)[0], destino)
    for u, punto in ((0.20, origen), (0.80, destino)):
        p, v, _, _ = arco.sample(u * arco.T)
        np.testing.assert_allclose(p[:2], punto[:2])
        np.testing.assert_allclose(v[:2], 0.0)
    assert min(np.linalg.norm(arco.sample(u * arco.T)[1]) for u in np.linspace(.02, .98, 100)) > 0
    np.testing.assert_allclose(arco.sample(arco.T / 2)[3], x)


def test_traslado_por_fases_gira_y_avanza_solo_a_altura_de_transito():
    z = np.array([0., 0., -1.])
    origen = np.array([.02, .22, .032])
    destino = np.array([.06, .24, .033])
    x0, x1 = np.array([1., 0., 0.]), np.array([0., 1., 0.])
    subir, viajar, bajar = traslado_por_fases(
        SimpleNamespace(p1=origen, z1=z, x_des=x0),
        SimpleNamespace(p0=destino, z0=z, x_des=x1), .09,
    )
    for fraccion in np.linspace(0, 1, 11):
        np.testing.assert_allclose(subir.sample(fraccion * subir.T)[0][:2], origen[:2])
        np.testing.assert_allclose(bajar.sample(fraccion * bajar.T)[0][:2], destino[:2])
        np.testing.assert_allclose(viajar.sample(fraccion * viajar.T)[0][2], .09)
    punto, _, _, eje = viajar.sample(viajar.T / 2)
    np.testing.assert_allclose(punto[:2], (origen[:2] + destino[:2]) / 2)
    np.testing.assert_allclose(eje, (x0 + x1) / np.sqrt(2))
    assert all(s.requiere_asentamiento for s in (subir, viajar, bajar))


def test_caballo_de_c6_a_descarte_encuentra_traslado_con_orientacion_radial():
    ruta = json.loads((ROOT / "reports/rutas/park_play_alto.json").read_text())
    park = dict(zip(ruta["juntas"], ruta["raw"][0]), gripper=2700)
    referencia = ROOT / "reports/vision_hibrida/tablero_imantado_a24y4dpc"
    proceso = subprocess.run(
        ["./py.sh", "control/pick_place_real.py", "c6", "D:L:0",
         "--piece", "knight", "--centrar_casilla", "--vision_hibrida", str(referencia),
         "--ibvs_reticula_modelo", str(referencia / "ibvs_reticula.json"),
         "--salida_directa_park", "--regreso_directo_park", "--pose", json.dumps(park),
         "--closing", "tangential", "--comp_mm", "-13", "-11.6",
         "--grasp_z_mm", "31.3", "--place_dz_mm", "0", "--extra_hover_mm", "20",
         "--open_margin_mm", "4", "--apertura_descenso_mm", "25.9", "--release_margin_mm", "2.5"],
        cwd=ROOT, capture_output=True, text=True, timeout=25,
    )
    salida = proceso.stdout + proceso.stderr
    assert proceso.returncode == 0, salida
    assert "giro y avance con orientación radial" in salida


@pytest.mark.parametrize("src, dst, pieza, centrar, ocupacion", [
    ("d4", "d5", "pawn", "N", {}),
    ("d4", "d5", "pawn", "N", {"e4": "king"}),
    ("d7", "d5", "pawn", "N", {"e8": "king", "f7": "pawn", "c7": "pawn"}),
    ("g8", "f6", "knight", "N", {"f8": "bishop", "h8": "rook"}),
    ("e4", "D:L:0", "pawn", "B", {"d4": "pawn"}),
])
@pytest.mark.parametrize("agil", [False, True])
def test_6_pasos_sin_verificacion_ni_simulacion(src, dst, pieza, centrar, ocupacion, agil):
    resultado = subprocess.run(
        ["./py.sh", "control/pick_place_real.py", src, dst, "--piece", pieza, "--arco_continuo",
         "--centrar", centrar, "--vision_hibrida", "reports/vision_hibrida/montaje_a",
         "--ocupacion", json.dumps(ocupacion), "--pose", json.dumps(POSE_PLAY),
         "--grasp_z_mm", "26.3", "--closing", "tangential",
         "--open_margin_mm", "4", "--comp_mm", "0", "0", *(["--agil"] if agil else [])],
        cwd=ROOT, capture_output=True, text=True, timeout=25,
    )
    salida = resultado.stdout + resultado.stderr
    assert resultado.returncode == 0, salida
    assert "PLAN OK (sin verificación ni simulación)" in salida
    assert "'descenso', 'cerrar', 'arco continuo', 'soltar', 'retirada'" in salida
    if agil and not dst.startswith("D:"):
        assert float(re.search(r"ARCO: ([\d.]+) s", salida)[1]) < 5.0


def test_la_captura_usa_6_pasos_y_vision_hibrida_en_todos_los_pasos(monkeypatch, tmp_path):
    monkeypatch.setitem(jugar.TURNO, "arco", True)
    monkeypatch.setitem(jugar.TURNO, "vision_hibrida", tmp_path)
    llamadas = []

    def mover_mock(args, timeout=600):
        llamadas.append(args)
        return 0, f"[{args[1]}->{args[2]}] hecho | 4 s"

    monkeypatch.setattr(jugar, "run", mover_mock)
    pasos = [("d5", "D:L:0", "pawn", chess.WHITE), ("d4", "d5", "pawn", chess.BLACK)]
    assert jugar.mover(pasos, ocupacion={"d4": "pawn", "d5": "pawn", "b5": "king"}) == (True, "")
    assert "--arco_continuo" in llamadas[0]
    assert "--vision_hibrida" in llamadas[0]
    assert "--arco_continuo" in llamadas[1]
    assert json.loads(llamadas[1][llamadas[1].index("--ocupacion") + 1]) == {"b5": "king"}


def test_verifica_durante_el_aparcado(monkeypatch, tmp_path):
    import ocupacion

    (tmp_path / "reports").mkdir()
    pose = tmp_path / "reports/pose_viva.json"
    pose.write_text(json.dumps({"fase": "play a park", "ts": 30}))
    monkeypatch.setattr(jugar, "ROOT", tmp_path)
    reloj = iter([0.0, 0.9, 2.0])
    monkeypatch.setattr(jugar, "time", SimpleNamespace(time=lambda: 30, monotonic=lambda: next(reloj)))
    tablero = chess.Board()
    imagen = np.zeros((2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(ocupacion, "fetch", lambda: imagen)
    monkeypatch.setattr(jugar, "ocupa", lambda _: jugar.esperada(tablero, ()))
    fotos = []
    jugar.verificar_al_aparcar(tablero, (), set(), 29, SimpleNamespace(wait=lambda _: False), fotos)
    assert len(fotos) == 1 and fotos[0] is imagen
