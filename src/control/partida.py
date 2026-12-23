#!/usr/bin/env python3
"""PARTIDA DE AJEDREZ humano (blancas) vs robot (negras): Stockfish + python-chess + camara fija (resta de fondo) + brazo.
Adaptado de la logica del paquete 'ajedrez' del companero (engine_node): la camara NO reconoce el tipo de pieza, solo vacia/blanca/negra; la partida se sigue con python-chess y la jugada del humano se
deduce probando todas las jugadas legales y quedandose con la que mejor explica lo que se ve.
  ./py.sh control/partida.py --selftest                 # prueba la logica sin camara ni robot
  ./py.sh control/partida.py                            # SIMULACION: lee la camara, deduce jugadas, imprime lo que haria el robot (NO mueve)
  ./py.sh control/partida.py --ejecutar                 # el robot ejecuta sus jugadas (pide confirmacion en cada una)
Capturas: el robot RETIRA primero la pieza capturada a la zona de descarte y luego mueve la pieza ganadora. Enroque: rey y torre. Al paso: retira el peon capturado."""
import argparse, subprocess, sys, time
from pathlib import Path
import chess, chess.engine
ROOT = Path(__file__).resolve().parent.parent
NOMBRE = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}

def ocupacion_esperada(board):
    """dict casilla -> 'B' (blanca) / 'N' (negra) / None"""
    return {chess.square_name(sq): (None if board.piece_at(sq) is None else ("B" if board.piece_at(sq).color == chess.WHITE else "N")) for sq in chess.SQUARES}

def leer_ocupacion():
    """ocupacion observada con la camara fija (resta de fondo, cualquier color); el brazo debe estar aparcado"""
    sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
    from ocupacion import ocupacion_por_casilla, fetch
    occ, _ = ocupacion_por_casilla(fetch())
    return occ

def inferir_jugada(board, obs, max_err=2, margen=2):
    """(jugada, motivo): la jugada legal (o 'nadie movio') cuya ocupacion esperada difiere en MENOS casillas de la observada"""
    def errores(b): e = ocupacion_esperada(b); return sum(1 for k in e if e[k] != obs[k])
    cand = [(None, errores(board))]
    for m in board.legal_moves:
        if m.promotion in (None, chess.QUEEN): board.push(m); cand.append((m, errores(board))); board.pop()
    cand.sort(key=lambda c: c[1]); (m1, e1), (m2, e2) = cand[0], cand[1]
    if m1 is None: return None, "el tablero se ve igual que antes"
    if e1 > max_err: return None, f"{e1} casillas no encajan con ninguna jugada (¿mano o pieza fuera de su casilla?)"
    if e2 - e1 < margen: return None, f"dudo entre {board.san(m1)} y {board.san(m2) if m2 else 'no mover'}"
    return m1, ""

def plan_robot(board, move, slot):
    """secuencia de movimientos del brazo [(origen, destino, tipo_pieza, color_pieza)] ANTES de hacer la jugada en `board`; 'D:L:n' = zona de descarte. slot() entrega la siguiente casilla de descarte.
    Captura: PRIMERO retira la pieza capturada, DESPUES mueve la ganadora. Al paso: retira el peon capturado. Enroque: rey y torre. Promocion: retira el peon (la dama de repuesto no esta automatizada)."""
    nm = chess.square_name; mover = board.piece_at(move.from_square); pasos = []
    if board.is_en_passant(move):
        sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square)); cap = board.piece_at(sq)
        pasos.append((nm(sq), slot(), NOMBRE[cap.piece_type], cap.color))
    elif board.is_capture(move):
        cap = board.piece_at(move.to_square); pasos.append((nm(move.to_square), slot(), NOMBRE[cap.piece_type], cap.color))
    if board.is_castling(move):
        r = chess.square_rank(move.from_square); ks = board.is_kingside_castling(move)
        pasos.append((nm(move.from_square), nm(move.to_square), "king", mover.color))
        pasos.append((nm(chess.square(7 if ks else 0, r)), nm(chess.square(5 if ks else 3, r)), "rook", mover.color))
    else:
        pasos.append((nm(move.from_square), nm(move.to_square), NOMBRE[mover.piece_type], mover.color))
    return pasos

def ejecutar_paso(src, dst, pieza, color, ejecutar):
    """un movimiento del brazo mediante campana.py (comprobacion previa por camara, planificacion, agarre con puerta de contacto, transporte, suelta)"""
    cmd = [str(ROOT / "py.sh"), "control/campana.py", src, dst, "--pieza", pieza, "--rapido", "--negras", "--vecinos", "--color_pieza", ("N" if color == chess.BLACK else "B"), "--mejorado"]                         # modo validado con piezas vecinas: sin servo de muneca (--negras vale para cualquier color: el agarre se verifica por contacto), hover vertical, precarga y despegue lento
    print(f"   brazo: {src} -> {dst} ({pieza} {'negra' if color == chess.BLACK else 'blanca'})   $ {' '.join(cmd[1:])}", flush=True)
    if not ejecutar: return True
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True); print("      " + "\n      ".join(l for l in r.stdout.splitlines() if l.strip() and "Warn" not in l)[:1500]); return r.returncode == 0

def selftest():
    print("== AUTOPRUEBA de la logica (sin camara ni robot) ==")
    b = chess.Board(); libre = iter(f"D:L:{i}" for i in range(14)); slot = lambda: next(libre)
    for uci in ("e2e4", "d7d5", "e4d5"):                                                                      # la ultima es una CAPTURA
        m = chess.Move.from_uci(uci); print(f"{b.san(m)}: plan del brazo =", plan_robot(b, m, slot)); b.push(m)
    # inferencia: a partir de e2e4 + ocupacion observada
    b = chess.Board(); obs = ocupacion_esperada(b); b2 = b.copy(); b2.push_san("e4"); obs = ocupacion_esperada(b2)
    m, mot = inferir_jugada(b, obs); print("humano jugo (inferido):", b.san(m) if m else mot)
    obs["e5"] = "B"; obs["h6"] = "N"                                                                          # 2 casillas de ruido
    m, mot = inferir_jugada(b, obs); print("con 2 errores de lectura:", b.san(m) if m else mot)
    obs["a5"] = "B"; obs["b5"] = "N"; obs["c5"] = "B"
    m, mot = inferir_jugada(b, obs); print("con 5 errores de lectura:", b.san(m) if m else mot)
    print("enroque:", plan_robot(chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"), chess.Move.from_uci("e8g8"), slot))
    print("al paso:", plan_robot(chess.Board("8/8/8/3pP3/8/8/8/4K2k w - d6 0 1"), chess.Move.from_uci("e5d6"), slot))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--ejecutar", action="store_true"); ap.add_argument("--humano", default="white", choices=["white", "black"])
    ap.add_argument("--skill", type=int, default=10); ap.add_argument("--think", type=float, default=0.5); ap.add_argument("--stockfish", default="/usr/games/stockfish"); ap.add_argument("--fen"); a = ap.parse_args()
    if a.selftest: return selftest()
    color_h = chess.WHITE if a.humano == "white" else chess.BLACK; board = chess.Board(a.fen) if a.fen else chess.Board(); libre = iter(f"D:L:{i}" for i in range(14)); slot = lambda: next(libre)
    eng = chess.engine.SimpleEngine.popen_uci(a.stockfish); eng.configure({"Skill Level": a.skill})
    try:
        while not board.is_game_over():
            if board.turn == color_h:
                input("TU TURNO: mueve, retira la mano y presiona Enter... ")
                if a.ejecutar: subprocess.run([str(ROOT / "py.sh"), "control/go_park.py", "--go"], cwd=ROOT, capture_output=True); time.sleep(1.0)
                m, mot = inferir_jugada(board, leer_ocupacion())
                if m is None: print(f"  no reconoci la jugada: {mot}. Acomoda las piezas y vuelve a intentar."); continue
                print(f"  humano: {board.san(m)}"); board.push(m)
            else:
                m = eng.play(board, chess.engine.Limit(time=a.think)).move; san = board.san(m); pasos = plan_robot(board, m, slot)
                print(f"ROBOT juega {san} ({m.uci()}): {len(pasos)} movimiento(s) del brazo")
                if a.ejecutar and input("  ¿ejecutar? [s/N] ").strip().lower() != "s": print("  cancelado"); break
                ok = all(ejecutar_paso(s, d, p, c, a.ejecutar) for s, d, p, c in pasos) if True else False
                if not ok: print("  el brazo reporto un fallo: paro la partida"); break
                board.push(m)
            print(board, "\n")
        print("fin:", board.result() if board.is_game_over() else "interrumpida")
    finally: eng.quit()

if __name__ == "__main__": main()
