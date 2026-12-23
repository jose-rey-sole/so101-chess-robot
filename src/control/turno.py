#!/usr/bin/env python3
"""UN TURNO de la partida (no interactivo): lee con la camara fija la jugada del humano respecto a la posicion guardada (reports/partida_estado.json), pide la respuesta a Stockfish y, con --ejecutar, la hace con el brazo
(campana.py --rapido --negras --vecinos; captura: primero retira la pieza capturada a la zona de descarte). Guarda la posicion nueva solo si todo salio bien.
  ./py.sh control/turno.py --nueva [--fen "..."]     # fija la posicion de partida (por defecto la inicial)
  ./py.sh control/turno.py                            # lee la jugada del humano y muestra la respuesta (sin mover)
  ./py.sh control/turno.py --ejecutar                 # ... y la ejecuta
  ./py.sh control/turno.py --solo_robot --ejecutar    # no lee jugada humana: el robot juega desde la posicion guardada"""
import sys, json, argparse, subprocess, time, chess, chess.engine
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); import partida as P
EST = ROOT / "reports/partida_estado.json"
ap = argparse.ArgumentParser(); ap.add_argument("--nueva", action="store_true"); ap.add_argument("--fen"); ap.add_argument("--ejecutar", action="store_true"); ap.add_argument("--solo_robot", action="store_true"); ap.add_argument("--skill", type=int, default=10); ap.add_argument("--think", type=float, default=0.5)
ap.add_argument("--peones", action="store_true", help="con --nueva: partida de PEONES (8 por bando); los reyes en a1/a8 son VIRTUALES (no se ponen en el tablero) y el robot solo mueve peones"); a = ap.parse_args()
FEN_PEONES = "k7/pppppppp/8/8/8/8/PPPPPPPP/K7 w - - 0 1"; VIRTUALES = ("a1", "a8")
if a.nueva: f_ = a.fen or (FEN_PEONES if a.peones else chess.STARTING_FEN); json.dump(dict(fen=f_, descarte=0, jugadas=[], peones=bool(a.peones)), open(EST, "w"), indent=1); print("posicion de partida guardada:", f_, "(partida de peones)" if a.peones else ""); sys.exit(0)
st = json.load(open(EST)); b = chess.Board(st["fen"]); PEONES = st.get("peones", False)
if PEONES:                                                       # los reyes virtuales no se ven: se ignoran en las comparaciones con la camara
    _esp, _leer = P.ocupacion_esperada, P.leer_ocupacion
    P.ocupacion_esperada = lambda bd: {**_esp(bd), **{s: None for s in VIRTUALES}}
    P.leer_ocupacion = lambda: {**_leer(), **{s: None for s in VIRTUALES}}
if b.is_game_over(): print("la partida ya termino:", b.result()); sys.exit(0)
if not a.solo_robot:
    obs = P.leer_ocupacion(); esp = P.ocupacion_esperada(b); print("casillas que cambiaron (esperado, visto):", {k: (esp[k], obs[k]) for k in esp if esp[k] != obs[k]} or "ninguna")
    m, mot = P.inferir_jugada(b, obs)
    if m is None: print("NO reconozco la jugada del humano:", mot); sys.exit(2)
    print("HUMANO jugo:", b.san(m)); st["jugadas"].append(b.san(m)); b.push(m)
    if b.is_game_over(): st["fen"] = b.fen(); json.dump(st, open(EST, "w"), indent=1); print("fin de la partida:", b.result()); sys.exit(0)
raiz = None
if PEONES:
    raiz = [mv for mv in b.legal_moves if b.piece_at(mv.from_square).piece_type == chess.PAWN and not mv.promotion and not b.is_en_passant(mv)]
    if not raiz: print("el robot no tiene movimientos de peon: fin de la demostracion"); sys.exit(0)
eng = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish"); eng.configure({"Skill Level": a.skill}); m = eng.play(b, chess.engine.Limit(time=a.think), root_moves=raiz).move; eng.quit()
n = [st["descarte"]]
def slot(): n[0] += 1; return f"D:L:{n[0] - 1}"
pasos = P.plan_robot(b, m, slot); san = b.san(m); print(f"ROBOT juega {san} ({m.uci()}): pasos del brazo = {[(s, d, p) for s, d, p, c in pasos]}")
if not a.ejecutar: print("(sin --ejecutar: no muevo el brazo ni guardo la posicion)"); sys.exit(0)
subprocess.run([str(ROOT / "py.sh"), "control/go_park.py", "--go"], cwd=ROOT, capture_output=True)
for s, d, p, c in pasos:
    if not P.ejecutar_paso(s, d, p, c, True): print(f"FALLO el paso {s}->{d}: paro. La posicion guardada NO se actualiza (revisar el tablero)."); subprocess.run([str(ROOT / "py.sh"), "control/go_park.py", "--go"], cwd=ROOT, capture_output=True); sys.exit(1)
subprocess.run([str(ROOT / "py.sh"), "control/go_park.py", "--go"], cwd=ROOT, capture_output=True); time.sleep(1.0)
b.push(m); st.update(fen=b.fen(), descarte=n[0]); st["jugadas"].append(san); json.dump(st, open(EST, "w"), indent=1)
obs = P.leer_ocupacion(); esp = P.ocupacion_esperada(b); dif = {k: (esp[k], obs[k]) for k in esp if esp[k] != obs[k]}
print("VERIFICACION tras la jugada del robot:", "el tablero coincide con la posicion" if not dif else f"DIFERENCIAS (esperado, visto): {dif}"); print("jugadas:", " ".join(st["jugadas"]))
