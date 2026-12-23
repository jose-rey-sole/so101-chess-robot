"""Lógica de la partida para el visor (monitor). No sabe nada del brazo ni de la cámara: eso lo hace un `Backend`.

Flujo de un ciclo:  turno_humano -> leyendo -> pensando -> moviendo -> verificando -> turno_humano  (o fin)
El humano siempre juega con blancas; el robot con negras.
"""
import io, random, threading, time
import chess, chess.engine, chess.pgn

TABLAS_CP = 50          # el robot acepta tablas si la evaluación (desde su punto de vista) es <= +50 cp en valor absoluto
VALOR = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
NOMBRE_PIEZA = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


class Motor:
    """Stockfish si existe; si no, un motor simple (solo para probar el visor sin Stockfish)."""
    def __init__(self, ruta=None):
        self.eng, self.nombre = None, "Motor simple (sin Stockfish)"
        for r in ([ruta] if ruta else []) + ["/usr/games/stockfish", "/usr/bin/stockfish", "stockfish"]:
            try:
                self.eng = chess.engine.SimpleEngine.popen_uci(r); self.nombre = "Stockfish"; break
            except Exception:
                continue
        self.nivel = 10

    def set_nivel(self, n):
        self.nivel = max(1, min(20, int(n)))
        if self.eng:
            self.eng.configure({"Skill Level": self.nivel})

    @staticmethod
    def _material(b):
        return sum(VALOR[p.piece_type] * (1 if p.color == chess.WHITE else -1) for p in b.piece_map().values())

    def elegir(self, b, think=0.5):
        if self.eng:
            return self.eng.play(b, chess.engine.Limit(time=think)).move
        # motor simple: 1 jugada de profundidad; mientras más bajo el nivel, más azar
        pts = []
        for m in b.legal_moves:
            b.push(m)
            v = -self._material(b) if b.turn == chess.WHITE else self._material(b)   # desde el punto de vista de quien movió
            if b.is_checkmate(): v += 10 ** 5
            b.pop(); pts.append((v + random.uniform(0, 400 * (21 - self.nivel) / 20), m))
        return max(pts, key=lambda t: t[0])[1]

    def eval_blancas_cp(self, b):
        if self.eng:
            s = self.eng.analyse(b, chess.engine.Limit(time=0.3))["score"].white()
            return s.score(mate_score=10000)
        return self._material(b)

    def cerrar(self):
        if self.eng:
            try: self.eng.quit()
            except Exception: pass


def motivo_fin(board):
    desenlace = board.outcome()
    return {
        chess.Termination.CHECKMATE: "jaque mate",
        chess.Termination.STALEMATE: "rey ahogado",
        chess.Termination.INSUFFICIENT_MATERIAL: "material insuficiente",
        chess.Termination.SEVENTYFIVE_MOVES: "regla de los 75 movimientos",
        chess.Termination.FIVEFOLD_REPETITION: "quíntuple repetición",
        chess.Termination.FIFTY_MOVES: "regla de los 50 movimientos",
        chess.Termination.THREEFOLD_REPETITION: "triple repetición",
    }.get(desenlace.termination if desenlace else None, "partida terminada")


def plan_robot(board, move, slot):
    """[(origen, destino, tipo_pieza, color)] que debe hacer el brazo ANTES de jugar `move` en `board` (misma lógica que partida.py)."""
    nm = chess.square_name; mover = board.piece_at(move.from_square); pasos = []
    if board.is_en_passant(move):
        sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square)); cap = board.piece_at(sq)
        pasos.append((nm(sq), slot(), NOMBRE_PIEZA[cap.piece_type], cap.color))
    elif board.is_capture(move):
        cap = board.piece_at(move.to_square); pasos.append((nm(move.to_square), slot(), NOMBRE_PIEZA[cap.piece_type], cap.color))
    if board.is_castling(move):
        r = chess.square_rank(move.from_square); ks = board.is_kingside_castling(move)
        pasos.append((nm(move.from_square), nm(move.to_square), "king", mover.color))
        pasos.append((nm(chess.square(7 if ks else 0, r)), nm(chess.square(5 if ks else 3, r)), "rook", mover.color))
    else:
        pasos.append((nm(move.from_square), nm(move.to_square), NOMBRE_PIEZA[mover.piece_type], mover.color))
    return pasos


class Juego:
    def __init__(self, backend, motor, escala_pensar=1.0):
        self.backend, self.motor = backend, motor
        self.lock = threading.RLock()
        self.pausa_ev = threading.Event(); self.pausa_ev.set()
        self.ocupado = False
        self.nombre_humano, self.nombre_robot = "Jugador", "Cherry_Bot"
        self.modo_partida = "stockfish"
        self.reset_partida(solo_estado=True)

    # ---------- estado ----------
    def reset_partida(self, solo_estado=False):
        with self.lock:
            self.board = chess.Board()
            self.fase = "inicio"            # inicio | turno_humano | leyendo | pensando | moviendo | verificando | fin
            self.pausado = False
            self.pendiente = None           # jugada elegida por el humano (solo simulación): {"uci","san"}
            self.plan = None                # jugada que va a hacer el robot: {"desde","hasta","san"}
            self.ultima = None              # última jugada: {"desde","hasta","quien"}
            self.aviso = ""
            self.tablas = "ninguna"         # ninguna | pensando | rechazada
            self.resultado = None           # {"marcador","motivo"}
            self.promocion = None
            self.sans = []; self.fens = [self.board.fen()]; self.filas = {}
            self.descarte = 0
            self.t_inicio = time.time()
            self.ver_san_humano = ""; self.ver_san_robot = ""

    @staticmethod
    def _vias_jaque(b):
        """Con jaque: quien lo da y TODAS las jugadas legales para salir (para dibujarlas con flechas)."""
        if not b.is_check():
            return None
        nombre = chess.square_name
        rey = nombre(b.king(b.turn))
        flecha = lambda desde, hasta: dict(desde=nombre(desde), hasta=hasta, pieza=b.piece_at(desde).symbol().lower())
        salidas = {}
        for m in b.legal_moves:                       # las cuatro coronaciones son una sola flecha
            salidas.setdefault((m.from_square, m.to_square), dict(flecha(m.from_square, nombre(m.to_square)), san=b.san(m)))
        return dict(ataques=[flecha(s, rey) for s in b.checkers()], salidas=list(salidas.values()))

    def snapshot(self):
        with self.lock:
            b = self.board
            filas = []
            for i in range(0, len(self.sans), 2):
                n = i // 2 + 1
                extra = self.filas.get(n, {})
                filas.append(dict(n=n, blanca=self.sans[i], negra=self.sans[i + 1] if i + 1 < len(self.sans) else extra.get("negra"),
                                  dur=extra.get("dur"), err_agarre=extra.get("err_agarre"), err_soltar=extra.get("err_soltar"),
                                  ok=extra.get("ok"), detalle=extra.get("detalle")))
            return dict(
                modo=self.backend.modo, motor=self.motor.nombre, fase=self.fase, pausado=self.pausado, aviso=self.aviso,
                humano=self.nombre_humano, robot=self.nombre_robot, nivel=self.motor.nivel,
                modo_partida=self.modo_partida, partida=str(self.t_inicio), promocion=self.promocion,
                movimientos_brazo=getattr(self.backend, "movimientos", 0),
                movimiento_brazo=getattr(self.backend, "movimiento", 0),
                legales=[m.uci() for m in b.legal_moves] if self.fase in ("turno_humano", "turno_operador") else [],
                fen=b.fen(), turno="b" if b.turn == chess.BLACK else "w", jaque=b.is_check(),
                vias_jaque=self._vias_jaque(b),
                ultima=self.ultima, plan=self.plan, pendiente=self.pendiente, pasos=self._pasos(), titulo=self._titulo(),
                jugadas=filas, sans=list(self.sans), fens=list(self.fens), capturas=self._capturas(), tablas=self.tablas,
                resultado=self.resultado, pgn=self._pgn(), tele=self.backend.telemetria(), transcurrido=int(time.time() - self.t_inicio))

    def _titulo(self):
        f = self.fase
        if f == "turno_humano": return "Tu turno"
        if f == "turno_operador": return f"Turno de {self.nombre_robot}"
        if f == "corona_humana": return "Elige la pieza"
        if f == "corona_robot": return "Cambia la pieza"
        if f == "leyendo": return "Leyendo tu jugada…"
        if f == "pensando": return "Pensando…"
        if f == "moviendo" and self.plan: return f"Jugando {self.plan['desde']} → {self.plan['hasta']}"
        if f == "verificando": return "Verificando el tablero…"
        if f == "fin": return "Fin de la partida"
        return ""

    def _pasos(self):
        f = self.fase
        h = self.ver_san_humano or "…"; r = self.ver_san_robot or "…"
        orden = ["turno_humano", "leyendo", "pensando", "moviendo", "verificando"]
        if f == "turno_operador":
            return [dict(t="Jugada del tablero leída", e="done"), dict(t="Elige tu jugada en la pantalla", e="now"),
                    dict(t="Mover el brazo", e="todo"), dict(t="Verificar el tablero", e="todo")]
        if f not in orden: return []
        i = orden.index(f)
        txt = [("Haz tu jugada", "Haz tu jugada"), ("Leer tu jugada", f"Leí tu jugada: {h}"), ("Elige tu jugada en la pantalla" if self.modo_partida == "dos" else "Cherry_Bot piensa", f"Jugada elegida · {r}"),
               ("Brazo en movimiento", "Brazo en movimiento"), ("Verificar el tablero", "Verificar el tablero")]
        out = []
        for k, (pend, hecho) in enumerate(txt):
            e = "done" if k < i else ("now" if k == i else "todo")
            if k == 2 and i == 2: e = "now"
            out.append(dict(t=hecho if e == "done" else pend, e=e))
        # los 5 estados -> 4 pasos visibles
        return out[1:] if i > 0 else out[:4]

    def _capturas(self):
        res = {"blancas": [], "negras": []}
        b = self.board.root()
        for m in self.board.move_stack:
            if b.is_en_passant(m):
                tipo = chess.PAWN
            else:
                tipo = b.piece_type_at(m.to_square) if b.is_capture(m) else None
            if tipo:
                res["negras" if b.turn == chess.WHITE else "blancas"].append(chess.piece_symbol(tipo))
            b.push(m)
        return res

    def _pgn(self):
        g = chess.pgn.Game.from_board(self.board); g.headers["White"] = self.nombre_humano; g.headers["Black"] = self.nombre_robot
        g.headers["Event"] = "SO-101 Ajedrez"; g.headers["Date"] = time.strftime("%Y.%m.%d")
        if self.resultado: g.headers["Result"] = self.resultado["marcador"]
        return str(g)

    # ---------- acciones ----------
    def nueva(self, nombre, nivel, modo="stockfish", nombre2=None):
        with self.lock:
            if self.ocupado or modo not in ("stockfish", "dos"): return False
            self.reset_partida()
            self.modo_partida = modo
            self.nombre_humano = (nombre or "Jugador").strip()[:24] or "Jugador"
            self.nombre_robot = ((nombre2 or "Jugador 2").strip()[:24] or "Jugador 2") if modo == "dos" else "Cherry_Bot"
            self.motor.set_nivel(nivel); self.backend.reposo(); self.fase = "turno_humano"
        return True

    def set_nivel(self, n):
        with self.lock:
            self.motor.set_nivel(n)

    def preview(self, desde="", hasta="", *, uci=None):
        with self.lock:
            if self.fase != "turno_humano" or self.ocupado or self.pausado: return False
            if self.board.turn != chess.WHITE: return False
            try:
                if uci:
                    desde, hasta = uci[:2], uci[2:4]
                m = chess.Move.from_uci(uci or desde + hasta)
                p = self.board.piece_at(m.from_square)
                if not m.promotion and p and p.piece_type == chess.PAWN and chess.square_rank(m.to_square) == 7: m = chess.Move.from_uci(desde + hasta + "q")
                if m not in self.board.legal_moves: self.aviso = f"{desde}{hasta} no es una jugada legal"; return False
                self.pendiente = dict(uci=m.uci(), san=self.board.san(m), desde=desde, hasta=hasta); self.aviso = ""
                return True
            except Exception:
                return False

    def corregir(self):
        with self.lock:
            self.pendiente = None; self.aviso = ""

    def pausar(self):
        with self.lock:
            self.pausado = not self.pausado
            (self.pausa_ev.clear() if self.pausado else self.pausa_ev.set())

    def esperar(self):
        self.pausa_ev.wait()

    def listo(self):
        with self.lock:
            if self.ocupado or self.fase != "turno_humano" or self.pausado: return False
            self.ocupado = True
        threading.Thread(target=self._ciclo, daemon=True).start()
        return True

    def rendirse(self, bando="w"):
        with self.lock:
            if self.ocupado or self.fase not in ("turno_humano", "turno_operador"): return False
            if bando not in ("w", "b") or (bando == "b" and self.modo_partida != "dos"): return False
            nombre = self.nombre_humano if bando == "w" else self.nombre_robot
            self.resultado = dict(marcador="0-1" if bando == "w" else "1-0", motivo=f"{nombre} se rinde")
            self.fase = "fin"; self.plan = None; self.pendiente = None
        return True

    def jugada(self, uci):
        with self.lock:
            if self.ocupado or self.fase != "turno_operador" or self.board.turn != chess.BLACK:
                return False
            try:
                m = self.board.parse_uci(uci or "")
            except (ValueError, TypeError):
                return False
            if not m:
                return False
            self.ocupado = True
            self.fase = "pensando"
        threading.Thread(target=self._ciclo, args=(m,), daemon=True).start()
        return True

    def cambiada(self):
        with self.lock:
            if self.fase != "corona_robot" or self.ocupado:
                return False
            self.promocion = None
            if not self._fin_si_toca():
                self.fase = "turno_humano"
            return True

    def ofrecer_tablas(self):
        with self.lock:
            if self.ocupado or self.fase != "turno_humano" or self.tablas == "pensando": return False
            self.tablas = "pensando"
        threading.Thread(target=self._resp_tablas, daemon=True).start()
        return True

    def cerrar_aviso(self):
        with self.lock:
            self.tablas = "ninguna"; self.aviso = ""

    # ---------- hilos ----------
    def _resp_tablas(self):
        time.sleep(1.2)
        cp = self.motor.eval_blancas_cp(self.board)           # + = mejor blancas; el robot juega negras
        with self.lock:
            if abs(cp) <= TABLAS_CP:
                self.resultado = dict(marcador="1/2-1/2", motivo="tablas por acuerdo"); self.fase = "fin"; self.tablas = "ninguna"
            else:
                self.tablas = "rechazada"

    def _fin_si_toca(self):
        b = self.board
        if not b.is_game_over(): return False
        self.resultado = dict(marcador=b.result(), motivo=motivo_fin(b)); self.fase = "fin"; self.plan = None
        return True

    def _ciclo(self, elegida=None):
        try:
            if elegida is None:
                # Leer la jugada blanca antes de pedir una respuesta.
                with self.lock:
                    self.fase = "leyendo"; self.aviso = ""; pend = self.pendiente
                m, motivo = self.backend.leer_jugada_humana(self.board, pend)
                if m is None:
                    with self.lock:
                        self.aviso = f"No reconocí tu jugada: {motivo}."; self.fase = "turno_humano"; self.pendiente = None
                    return
                with self.lock:
                    self.ver_san_humano = self.board.san(m); self.ultima = dict(desde=chess.square_name(m.from_square), hasta=chess.square_name(m.to_square), quien="humano")
                    self.board.push(m); self.sans.append(self.ver_san_humano); self.fens.append(self.board.fen()); self.pendiente = None
                    if self._fin_si_toca(): return
                    if self.modo_partida == "dos":
                        self.fase = "turno_operador"
                        return
                    self.fase = "pensando"
                time.sleep(0.4); self.esperar()
            rm = elegida if elegida is not None else self.motor.elegir(self.board)
            with self.lock:
                self.ver_san_robot = self.board.san(rm)
                self.plan = dict(desde=chess.square_name(rm.from_square), hasta=chess.square_name(rm.to_square),
                                 san=self.ver_san_robot, pieza=self.board.piece_at(rm.from_square).symbol().lower())
                def slot():
                    self.descarte += 1; return f"D:L:{self.descarte - 1}"
                pasos = plan_robot(self.board, rm, slot); self.fase = "moviendo"; t0 = time.time()
            # 3) el brazo mueve
            res = self.backend.ejecutar(self.board, rm, pasos, self.esperar)
            if not res.get("ok", False):
                with self.lock:
                    self.aviso = "El brazo reportó un fallo. Revisa el tablero."
                    self.fase = "turno_operador" if self.modo_partida == "dos" else "pensando"; self.plan = None
                return
            with self.lock:
                self.fase = "verificando"
            time.sleep(0.8); self.esperar()
            with self.lock:
                n = len(self.sans) // 2 + 1 if len(self.sans) % 2 == 0 else (len(self.sans) + 1) // 2
                self.ultima = dict(desde=self.plan["desde"], hasta=self.plan["hasta"], quien="robot")
                self.board.push(rm); self.sans.append(self.ver_san_robot); self.fens.append(self.board.fen())
                self.filas[(len(self.sans)) // 2] = dict(dur=round(time.time() - t0), err_agarre=res.get("err_agarre"), err_soltar=res.get("err_soltar"), ok=True)
                self.plan = None
                if rm.promotion:
                    self.promocion = dict(tipo="cambiar", pieza=chess.piece_symbol(rm.promotion), hasta=chess.square_name(rm.to_square))
                    self.fase = "corona_robot"
                    return
                if self._fin_si_toca(): return
                self.fase = "turno_humano"
        finally:
            with self.lock:
                self.ocupado = False
