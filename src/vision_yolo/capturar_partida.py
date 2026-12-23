#!/usr/bin/env python3
"""Captura fotos REALES de la camara fija (vista nueva) con la posicion conocida, para reentrenar el modelo.
Juegas una partida contigo mismo; tras CADA jugada que escribes, el script toma la foto y guarda foto + FEN.

  python -I vision_yolo/capturar_partida.py [--luz normal] [--fen "..."] [--espera 2.0]

Comandos (se escribe y Enter):
  e4 | Nf3 | exd5 | O-O | e2e4     una jugada (SAN o UCI). Mueve la pieza A MANO, retira la mano, y entonces escribe la jugada.
  luz fuerte | luz tenue | luz ...  cambia la etiqueta de luz y RETOMA la foto de la misma posicion (cambia antes la luz de la sala)
  foto                              repite la foto de la posicion actual (misma luz)
  deshacer                          anula la ultima jugada Y borra sus fotos (si te equivocaste al escribirla)
  tablero                           vuelve a mostrar el tablero esperado
  salir                             termina

Orientacion de la camara (medida en la foto): rangos 8..1 de IZQUIERDA a DERECHA (las blancas a la DERECHA), columnas a..h de ABAJO hacia ARRIBA (a1 = esquina inferior derecha).
NO muevas la camara ni el tablero durante la sesion. Mano y brazo fuera de la imagen al capturar."""
import sys, json, time, argparse, urllib.request
from datetime import datetime
from pathlib import Path
import numpy as np, cv2, chess

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8766/fixed_raw.jpg"
# Modo --guiada: partida de 47 jugadas (Evergreen, con capturas y enroque); el script dice que pieza mover y tu solo pulsas Enter.
GUIA = ("e4 e5 Nf3 Nc6 Bc4 Bc5 b4 Bxb4 c3 Ba5 d4 exd4 O-O d3 Qb3 Qf6 e5 Qg6 Re1 Nge7 Ba3 b5 Qxb5 Rb8 Qa4 Bb6 Nbd2 Bb7 Ne4 Qf5 Bxd3 Qh5 "
        "Nf6+ gxf6 exf6 Rg8 Rad1 Qxf3 Rxe7+ Nxe7 Qxd7+ Kxd7 Bf5+ Ke8 Bd7+ Kf8 Bxe7").split()
CAMBIOS_LUZ = {16: "fuerte", 32: "tenue"}                    # antes de la jugada n.º 17 y 33 (indice 0-based 16 y 32): reparto en tercios (~17 fotos con cada luz)
NOMBRE = {chess.PAWN: "PEÓN", chess.KNIGHT: "CABALLO", chess.BISHOP: "ALFIL", chess.ROOK: "TORRE", chess.QUEEN: "DAMA", chess.KING: "REY"}
CL = [f"{c}{p}" for c in "wb" for p in "PNBRQK"]
LUCES = ["normal", "fuerte", "tenue"]
def clase(p): return ("w" if p.color else "b") + p.symbol().upper()

def cobertura_previa():
    """cuantas veces se ha visto cada (clase, casilla) en fotos ya etiquetadas (dataset_real/meta.json): {clase: {casilla: n}}"""
    cov = {c: {} for c in CL}; f = ROOT / "dataset_real/meta.json"
    if f.exists():
        for v in json.loads(f.read_text()).values():
            for b in v["cajas"]: d = cov[CL[b["cls"]]]; d[chess.parse_square(b["sq"])] = d.get(chess.parse_square(b["sq"]), 0) + 1
    return cov

def anota(cov, board, signo=1):
    for sq, p in board.piece_map().items(): d = cov[clase(p)]; d[sq] = d.get(sq, 0) + signo
    for d in cov.values():
        for k in [k for k, v in d.items() if v <= 0]: del d[k]

def zona(sq):
    """9 zonas: profundidad (columnas a-c cerca de la camara / d-f / g-h lejos) x lateral (rangos 1-3 derecha / 4-6 centro / 7-8 izquierda)"""
    return (min(chess.square_file(sq) // 3, 2), min(chess.square_rank(sq) // 3, 2))

def zonas_vistas(cov):
    """{clase: {zona: n}} (n = veces que esa clase aparecio en esa zona)"""
    z = {c: {} for c in CL}
    for c, d in cov.items():
        for sq, k in d.items(): z[c][zona(sq)] = z[c].get(zona(sq), 0) + k
    return z

def siguiente_paso(board, cov, rng, m, evitar):
    """elige m movimientos (origen, destino) de piezas distintas a casillas VACIAS. Prioridad: clases que cubren MENOS de las 9 zonas del tablero y, dentro de ellas, la zona donde menos han aparecido
    (un pequeno extra por casillas nunca pisadas). `evitar` = casillas de las piezas movidas en el paso anterior. Peones solo en filas 2-7."""
    piezas = dict(board.piece_map()); vacias = [s for s in chess.SQUARES if s not in piezas]; zv = zonas_vistas(cov); movs, up, ut = [], set(), set()
    for _ in range(m):
        mejor = None
        for sq, p in piezas.items():
            if sq in up or sq in evitar: continue
            cls = clase(p); prio = 1.0 / (1 + len(zv[cls]))
            for t in vacias:
                if t in ut or (p.piece_type == chess.PAWN and chess.square_rank(t) in (0, 7)): continue
                necesidad = 1.0 / (1 + zv[cls].get(zona(t), 0)); nueva = 0.05 if cov[cls].get(t, 0) == 0 else 0.0
                sc = prio * necesidad + nueva - 0.004 * chess.square_distance(sq, t) + rng.random() * 0.02
                if mejor is None or sc > mejor[0]: mejor = (sc, sq, t)
        if mejor is None: break
        _, sq, t = mejor; movs.append((sq, t)); up.add(sq); ut.add(t); zv[clase(piezas[sq])][zona(t)] = zv[clase(piezas[sq])].get(zona(t), 0) + 1       # cuenta ya este destino para el siguiente movimiento del mismo paso
    return movs

def donde(sq):
    """casilla + como encontrarla en la imagen de la camara (columna a..h de ABAJO hacia arriba, fila 1..8 de DERECHA a izquierda)"""
    n = chess.square_name(sq); return f"{n.upper()}  ({chess.square_file(sq) + 1}ª desde abajo, {chess.square_rank(sq) + 1}ª desde la derecha)"


def frame():
    return cv2.imdecode(np.frombuffer(urllib.request.urlopen(URL, timeout=5).read(), np.uint8), cv2.IMREAD_COLOR)


def captura_estable(espera, intentos=6):
    """espera a que la mano salga: toma dos fotos separadas 0.5 s y exige que casi ningun pixel cambie (suavizadas, para ignorar el ruido del sensor: en escena quieta salen 0 px de cambio > 20; una mano moviendose, miles); devuelve (imagen, estable)"""
    g = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (0, 0), 3).astype(np.int16)
    time.sleep(espera); a = frame()
    for _ in range(intentos):
        time.sleep(0.5); b = frame()
        if int((np.abs(g(a) - g(b)) > 20).sum()) < 2000: return b, True
        a = b
    return a, False


def mostrar(board):
    """tablero como lo ve la camara: filas = columnas h..a (arriba->abajo), columnas = rangos 8..1 (izquierda->derecha)"""
    print("\n        " + "  ".join(str(r) for r in range(8, 0, -1)) + "      (rangos; blancas a la DERECHA)")
    for f in range(7, -1, -1):
        fila = []
        for r in range(7, -1, -1):
            p = board.piece_at(chess.square(f, r)); fila.append(p.symbol() if p else ".")
        print(f"   {'abcdefgh'[f]}    " + "  ".join(fila) + ("      <- columna a (abajo)" if f == 0 else ""))
    print(f"   turno: {'BLANCAS' if board.turn else 'NEGRAS'} | FEN: {board.fen()}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--luz", default="normal"); ap.add_argument("--fen"); ap.add_argument("--espera", type=float, default=2.0); ap.add_argument("--salida", type=Path)
    ap.add_argument("--guiada", action="store_true", help="el script indica cada jugada de una partida de 47; tu solo mueves la pieza y pulsas Enter (sin escribir jugadas)")
    ap.add_argument("--cobertura", action="store_true", help="el script reubica 3-4 piezas por paso para que cada pieza pase por TODAS las zonas del tablero (datos para el modelo); sin escribir jugadas")
    ap.add_argument("--pasos", type=int, default=40); ap.add_argument("--mueve", type=int, default=4, help="piezas a mover por paso"); ap.add_argument("--luz_cada", type=int, default=7, help="pasos entre cambios de luz (normal->fuerte->tenue->...)"); ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    out = a.salida or ROOT / "real_nueva/partidas" / datetime.now().strftime("%Y%m%d_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    reg = out / "registro.jsonl"; board = chess.Board(a.fen) if a.fen else chess.Board(); luz = a.luz; n = 0; hist = []   # hist: (san, [fotos])

    def tomar(san, ply=None):
        nonlocal n
        try: img, ok = captura_estable(a.espera)
        except Exception as e: print(f"   !! no pude leer la camara ({e}). ¿Esta enchufada? No se guardo nada."); return None
        n += 1; nombre = f"{n:03d}_{luz}.jpg"; cv2.imwrite(str(out / nombre), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with reg.open("a") as f: f.write(json.dumps(dict(foto=nombre, fen=board.fen(), luz=luz, san=san, ply=len(board.move_stack) if ply is None else ply, estable=ok, t=time.time())) + "\n")
        print(f"   foto {nombre} guardada" + ("" if ok else "  (AVISO: la imagen se movia; usa 'foto' para repetirla)")); return nombre

    print(f"Sesion: {out}\nLuz actual: {luz}. Empiezo con la posicion {'dada' if a.fen else 'INICIAL'}: colocala, retira la mano y pulsa Enter.")
    def anular():
        """quita la ultima jugada y borra sus fotos; False si no hay nada que anular"""
        if len(hist) <= 1: return False
        san, fotos = hist.pop(); board.pop()
        for f in fotos:
            if f and (out / f).exists(): (out / f).unlink()
        lineas = [l for l in reg.read_text().splitlines() if json.loads(l)["foto"] not in set(fotos)]; reg.write_text("".join(l + "\n" for l in lineas)); return san

    mostrar(board); input("[Enter para la foto inicial] "); f0 = tomar("inicio"); hist.append(("inicio", [f0] if f0 else []))
    if a.cobertura:
        board.castling_rights = 0; rng = np.random.default_rng(a.semilla); cov = cobertura_previa(); previo = sum(len(d) for d in cov.values()); anota(cov, board); pasos = []; evitar = set(); i = 0     # pasos: (fen_antes, movs, fotos, luz_antes)
        print(f"Cobertura previa: {previo} combinaciones (pieza, casilla) ya vistas en fotos anteriores. Objetivo: ampliarlas con {a.pasos} pasos de {a.mueve} piezas.")
        while i < a.pasos:
            luz_i = LUCES[(i // a.luz_cada) % len(LUCES)]
            if luz_i != luz:
                luz = luz_i; print(f"\n=== CAMBIO DE LUZ: ahora luz {luz.upper()} ({'normal de la sala' if luz == 'normal' else ('lampara/linterna lateral, con reflejos' if luz == 'fuerte' else 'apaga una luz de la sala')}). ==="); input("    Cambia la luz y pulsa Enter... ")
            movs = siguiente_paso(board, cov, rng, a.mueve, evitar)
            print(f"\n──────── Paso {i + 1} de {a.pasos} · luz {luz.upper()} · mueve {len(movs)} piezas (en cualquier orden) ────────")
            for k, (sq, t) in enumerate(movs, 1): p = board.piece_at(sq); print(f"  {k}) {NOMBRE[p.piece_type]} {'blanco' if p.color else 'negro'}:  de {donde(sq)}  →  a {donde(t)}")
            s = input("  Retira la mano y pulsa ENTER  (o escribe: atras = deshacer el paso anterior | tablero | salir): ").strip().lower()
            if s in ("salir", "q"): break
            if s == "tablero": mostrar(board); continue
            if s in ("atras", "deshacer"):
                if not pasos: print("   no hay nada que anular"); continue
                fen0, movs0, fotos0, luz0 = pasos.pop(); anota(cov, board, -1); board.set_fen(fen0); board.castling_rights = 0       # quita SOLO la foto anulada (la anterior ya estaba contada)
                for f in fotos0:
                    if f and (out / f).exists(): (out / f).unlink()
                lineas = [l for l in reg.read_text().splitlines() if json.loads(l)["foto"] not in set(fotos0)]; reg.write_text("".join(l + "\n" for l in lineas)); i -= 1; evitar = set()
                print(f"   anulado el paso {i + 1} (foto borrada). Devuelve las piezas a su sitio (el tablero debe quedar asi) y pulsa Enter para repetirlo."); mostrar(board); continue
            fen0 = board.fen()
            for sq, t in movs: pz = board.remove_piece_at(sq); board.set_piece_at(t, pz)
            anota(cov, board); evitar = {t for _, t in movs}; f = tomar(f"cobertura:{i + 1}", ply=i + 1); pasos.append((fen0, movs, [f] if f else [], luz)); mostrar(board); i += 1
        print(f"\nFin. {n} fotos en {out}\nPiezas: casillas DISTINTAS vistas por clase (de 64): " + "  ".join(f"{c} {len(cov[c])}" for c in CL) + f"\nRegistro: {reg}"); return
    if a.guiada:
        i = 0
        while i < len(GUIA):
            if i in CAMBIOS_LUZ and luz != CAMBIOS_LUZ[i]:
                luz = CAMBIOS_LUZ[i]; print(f"\n=== CAMBIO DE LUZ: ahora luz {luz.upper()} ({'lampara/linterna lateral, con reflejos' if luz == 'fuerte' else 'apaga una luz de la sala'}). ==="); input("    Cambia la luz, retira la mano y pulsa Enter para repetir la foto de esta posicion... ")
                f = tomar(hist[-1][0]); hist[-1][1].append(f) if f else None
            mv = board.parse_san(GUIA[i]); p = board.piece_at(mv.from_square); cap = board.piece_at(mv.to_square) if board.is_capture(mv) and not board.is_en_passant(mv) else None
            print(f"\n──────── Jugada {i + 1} de {len(GUIA)} · {'BLANCAS' if board.turn else 'NEGRAS'} ────────")
            if cap: print(f"  1) QUITA la pieza que esta en {donde(mv.to_square)}  [{NOMBRE[cap.piece_type]} {'blanco' if cap.color else 'negro'}] y ponla FUERA de la imagen de la camara")
            print(f"  {'2' if cap else '1'}) MUEVE el {NOMBRE[p.piece_type]} {'blanco' if p.color else 'negro'}:  de {donde(mv.from_square)}  →  a {donde(mv.to_square)}")
            if board.is_castling(mv):
                r = chess.square_rank(mv.from_square); ks = board.is_kingside_castling(mv); print(f"  +) ENROQUE: mueve TAMBIÉN la torre de {chess.square_name(chess.square(7 if ks else 0, r)).upper()} a {chess.square_name(chess.square(5 if ks else 3, r)).upper()}")
            s = input("  Retira la mano y pulsa ENTER  (o escribe: atras = corregir la anterior | tablero | salir): ").strip().lower()
            if s in ("salir", "q"): break
            if s == "tablero": mostrar(board); continue
            if s in ("atras", "deshacer"):
                san = anular()
                if san: i -= 1; print(f"   anulada {san} (fotos borradas). Devuelve las piezas a su sitio y pulsa Enter para repetirla."); mostrar(board)
                else: print("   no hay nada que anular")
                continue
            san = board.san(mv); board.push(mv); f = tomar(san); hist.append((san, [f] if f else [])); mostrar(board); i += 1
        print(f"\nFin del modo guiado. {n} fotos en {out}\nRegistro: {reg}"); return
    while True:
        try: s = input(f"[{len(board.move_stack)} jugadas | luz {luz} | fotos {n}] jugada> ").strip()
        except (EOFError, KeyboardInterrupt): break
        if not s: continue
        if s in ("salir", "q", "exit"): break
        if s == "tablero": mostrar(board); continue
        if s == "foto": f = tomar(hist[-1][0]); hist[-1][1].append(f) if f else None; continue
        if s.startswith("luz "): luz = s.split(None, 1)[1].strip().replace(" ", "_"); input(f"   luz = {luz}. Cambia la luz de la sala, retira la mano y pulsa Enter para retomar la foto... "); f = tomar(hist[-1][0]); hist[-1][1].append(f) if f else None; continue
        if s == "deshacer":
            san = anular()
            if not san: print("   nada que deshacer"); continue
            print(f"   anulada {san} (fotos borradas). Devuelve la pieza a su sitio."); mostrar(board); continue
        try:
            try: mv = board.parse_san(s)
            except ValueError: mv = chess.Move.from_uci(s.lower()); assert mv in board.legal_moves
        except Exception: print("   jugada no valida en esta posicion (usa SAN: e4, Nf3, exd5, O-O, o UCI: e2e4). Nada guardado."); continue
        san = board.san(mv); board.push(mv); f = tomar(san); hist.append((san, [f] if f else [])); mostrar(board)
    print(f"\nFin. {n} fotos en {out}\nRegistro: {reg}")


if __name__ == "__main__":
    main()
