#!/usr/bin/env python3
"""Mover una pieza con la cinematica calibrada (src/calibrado). Lo llama jugar.py SOLO con --calibrado, en lugar de campana.py,
con los mismos argumentos y la misma respuesta ("[origen->destino] hecho"). Si no puede planear sin riesgo, NO cambia de
controlador: responde PLAN NO DISPONIBLE y el juego pregunta (reintentar, mover a mano o salir). Siempre Slotine-Li.
  ./py.sh control/mover_calibrado.py e7 e5 --pieza pawn --color_pieza N [--solo_simular]"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALIB = ROOT / "calibrado"
PINZA = [os.environ.get("SO101_LEROBOT_PYTHON", sys.executable), "-I", str(ROOT / "dinamica/pinza.py")]
TURNO = ROOT / "reports/calibrado_turno.json"
ARRIBA = CALIB / "quedo_arriba.json"          # donde quedo el brazo entre los dos pasos de un turno
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "control"))
from confirmaciones import PLAN_NO_DISPONIBLE          # noqa: E402


def piezas_del_tablero(estado, sin_park):
    """{casilla: tipo} antes de este paso, segun la partida guardada (y lo ya movido en este turno)."""
    import chess
    st = json.loads(Path(estado).read_text())
    fen = st.get("robot_pendiente_fen") or st["fen"]
    nombre = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}
    piezas = {chess.square_name(s): nombre[p.piece_type] for s, p in chess.Board(fen).piece_map().items()}
    if sin_park and TURNO.exists():                                   # 2o paso de captura o enroque
        previo = json.loads(TURNO.read_text())
        if previo["fen"] == fen:
            tipo = piezas.pop(previo["origen"], previo["pieza"])
            if not previo["destino"].startswith("D:"):
                piezas[previo["destino"]] = tipo
    return piezas, fen


def correr(cmd, **kw):
    return subprocess.run(cmd, cwd=ROOT, text=True, **kw)


def ruta(destino):
    p = correr([str(ROOT / "py.sh"), "control/ruta.py", destino, "--go"], capture_output=True)
    if p.returncode != 0:
        print(f"PARADO: no pude ir a {destino}: {(p.stdout + p.stderr).strip().splitlines()[-1][:200]}")
        sys.exit(8)
    print(f"FASE ruta a {destino}", flush=True)


def leer_encoders():
    """-> ('park' | 'play' | 'otro', lectura)"""
    import ruta as RT
    from so101_kin import load_config
    d = RT.Driver(load_config()["real_robot"]["port"])
    try:
        r = RT.leer(d)
        return ("otro" if r is None else RT.estado_brazo(r)), r
    finally:
        d.close()


def donde_esta():
    return leer_encoders()[0]


def sigue_ahi(casilla, color):
    """¿La camara fija todavia ve la pieza en su casilla? (para repetir un agarre fallido sin arriesgar)"""
    try:
        from servo_hibrido import foto
        import vision_red
        return vision_red.ocupa(foto("fixed")[0]).get(casilla) == color
    except Exception as e:
        print(f"FASE no pude mirar el tablero para reintentar: {e}", flush=True)
        return False


def quedo_arriba(fen, lectura):
    """Si el paso anterior de este turno dejo el brazo encima de su destino (y sigue ahi), su postura; si no, None."""
    if not ARRIBA.exists():
        return None
    info = json.loads(ARRIBA.read_text())
    if info["fen"] != fen or (lectura is not None and max(abs(a - b) for a, b in zip(lectura, info["raw"])) > 90):
        return None
    return info


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("origen"); ap.add_argument("destino")
    ap.add_argument("--pieza", default="pawn"); ap.add_argument("--color_pieza", default="N")
    ap.add_argument("--sin_park", action="store_true"); ap.add_argument("--queda_en_play", action="store_true"); ap.add_argument("--solo_simular", action="store_true")
    ap.add_argument("--estado_juego", default=str(ROOT / "reports/partida_estado.json"))
    a, _ = ap.parse_known_args()
    marca = f"[{a.origen}->{a.destino}]"
    t0 = time.time()
    try:
        sys.path.insert(0, str(CALIB))
        import numpy as np
        import plan_mover as M
        piezas, fen = piezas_del_tablero(a.estado_juego, a.sin_park)
        donde, lectura = (("play" if a.sin_park else "park"), None) if a.solo_simular else leer_encoders()
        previo = quedo_arriba(fen, lectura) if a.sin_park else None
        if previo:                                                    # 2o paso: directo desde donde solto la anterior
            donde = np.array(previo["q"])
        elif donde == "otro":                                         # pose rara: primero a PLAY por el camino seguro
            ruta("play"); donde = "play"
        if a.destino.startswith("D:"):
            lado, ocupadas = a.destino.split(":")[1], int(a.destino.split(":")[2]) + 1
        else:
            lado, ocupadas = "L", int(json.loads(Path(a.estado_juego).read_text()).get("descarte", 0))
        descartadas = [f"D:{lado}:{i}" for i in range(ocupadas)]
        if previo:                                                    # incluye la que acaba de dejar el paso anterior
            descartadas = previo.get("descartadas", []) or descartadas
        caja = os.environ.get("SO101_CAJA") == "1" and a.destino.startswith("D:")      # comidas: a la cajita de home
        plan = M.planificar(a.origen, a.destino, a.pieza, a.color_pieza, piezas, desde=donde,
                            hasta="arriba" if a.queda_en_play and not caja else "park", descartadas=descartadas, caja=caja)
    except Exception as e:                                            # sin plan seguro (o cualquier fallo): preguntar, no cambiar de controlador
        print(f"PLAN NO DISPONIBLE: {e}", flush=True)
        if not a.solo_simular and a.sin_park:                         # 2o paso: el brazo estaba arriba, se aparca
            ruta("park")
        return PLAN_NO_DISPONIBLE
    print(f"FASE plan calibrado en {time.time() - t0:.1f} s | holgura minima {min(plan['holgura'], 99):.1f} mm", flush=True)
    if a.solo_simular:
        print(f"{marca} SIMULACION OK (calibrado)")
        return 0
    archivo = CALIB / "plan_actual.npz"
    st = json.loads(Path(a.estado_juego).read_text())
    meta = dict(jugada=f"{a.origen}->{a.destino}", pieza=a.pieza, fen=fen, partida=(st.get("carpetas") or [""])[-1], caja=caja,
                hora=time.strftime("%F %T"))
    np.savez(archivo, meta=json.dumps(meta), q=plan["q"], corr=plan["corr"], lim_vib=plan["lim_vib"], eventos=json.dumps(plan["eventos"]), R_tablero=plan["R_tablero"], play_raw=plan["play_raw"],
             fin_raw=plan["fin_raw"], suelta=plan["suelta"])
    ARRIBA.unlink(missing_ok=True)                                    # el brazo se va a mover: lo anotado deja de valer
    p = correr(["/usr/bin/python3", str(CALIB / "mover_run.py"), str(archivo)], capture_output=True,
               env={**{k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    en_home = bool(plan["suelta"]) and (isinstance(donde, str) and donde == "park")      # empezo y acabo en home
    if p.returncode == 3 and (caja or en_home) and sigue_ahi(a.origen, a.color_pieza):
        print("FASE la pinza llego vacia y la pieza sigue en su casilla: reintento", flush=True)
        p = correr(p.args, capture_output=True, env={**{k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")},
                                                      "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    print("\n".join(l for l in p.stdout.splitlines() if l.startswith(("FASE ", "ronda", "!!!"))), flush=True)
    if p.returncode not in (0, 3):
        print(f"{marca} PARADO: el movimiento se detuvo; el brazo queda sostenido donde esta. {(p.stdout + p.stderr).strip().splitlines()[-1][:200]}")
        return 1
    if p.returncode == 3 and caja:                       # si siguiera, pondria la otra pieza encima de esta
        print(f"{marca} PARADO: la pinza no agarro la pieza (dos intentos). El brazo esta en home: retirala a mano.")
        return 3
    if p.returncode == 3:                                # sin parar: la camara confirmara el tablero
        print("FASE AVISO: la pinza llego vacia; si la pieza no se movio, muevela tu a mano", flush=True)
    TURNO.write_text(json.dumps(dict(fen=fen, origen=a.origen, destino=a.destino, pieza=a.pieza)))
    if a.queda_en_play and not caja:
        ARRIBA.write_text(json.dumps(dict(fen=fen, q=plan["q"][-1].tolist(), raw=[int(v) for v in plan["fin_raw"]], descartadas=descartadas)))
    print(f"{marca} hecho | calibrado | {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
