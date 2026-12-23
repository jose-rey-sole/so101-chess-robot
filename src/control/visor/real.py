"""Visor en vivo de control/jugar.py, con órdenes locales opcionales.
No abre el puerto serie, no abre las camaras y no mueve nada: lee los archivos que el juego ya escribe (estado, registro, revision, registros del brazo).
Lo que no se puede saber sin tocar el bus se entrega como None (la interfaz muestra "–")."""
import csv, json, math, re, sys, threading, time
from pathlib import Path
import chess
from juego import Juego

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from visor_canal import Buzon, leer_json, escribir_json

ESTADO = ROOT / "reports/partida_estado.json"; PARTIDAS = ROOT / "reports/partidas"; VIVO = ROOT / "reports/live_status.json"
TICKS = ROOT / "control/reports/phase2/pick_place_ticks.csv"; MUESTRAS = ROOT / "control/reports/phase2/pick_place_real.csv"
JUNTAS = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll", "gripper"]
INICIAL_PEONES = "k7/pppppppp/8/8/8/8/PPPPPPPP/K7 w - - 0 1"
FASES = {"giro alto": "Giro", "subir seguro": "Subida", "a hover origen": "Aproximación", "descenso": "Descenso", "cerrar": "Agarre", "ascenso con pieza": "Ascenso",
         "descenso destino": "Transporte", "transporte": "Transporte", "arco continuo": "Traslado continuo",
         "centrado origen": "Centrado", "soltar": "Suelta", "retirada": "Retirada", "realineacion": "Realineación"}

PASO_BRAZO = {
    "park a play": 0, "subir seguro": 0, "elevar antes de girar": 0, "giro alto": 0,
    "a hover origen": 0, "realineacion": 0, "descenso": 1, "cerrar": 1,
    "ascenso con pieza": 2, "arco continuo": 2, "transporte": 2, "descenso destino": 2,
    "soltar": 3, "retirada": 4, "play a park": 4, "elevar para PARK": 4,
    "giro hacia PARK": 4, "descenso a PARK": 4, "retirada corta para PARK": 4,
    "elevar con captura": 2, "girar con captura": 2, "llegar a PARK con captura": 2, "soltar en PARK": 3,
}


def cola(ruta, n=65536):
    try:
        with open(ruta, "rb") as f:
            f.seek(0, 2); f.seek(max(f.tell() - n, 0)); return f.read().decode(errors="replace").splitlines()
    except OSError: return []


def juego_en_marcha():
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try: c = p.read_bytes().split(b"\0")
        except OSError: continue
        if any(x.endswith(b"control/jugar.py") for x in c[:3]): return True
    return False


class Telemetria:
    modo = "real"

    def __init__(self):
        self.h_err, self.h_vel = [], []
        self.h_q, self.h_q_obj = [[] for _ in JUNTAS], [[] for _ in JUNTAS]
        self.prev, self.ultimo_t = None, 0
        self.temp = [None] * 6
        self.movimiento, self.paso, self.inicio_movimiento = None, -1, 0

    def nueva_etapa(self, identificador, desde):
        if self.movimiento != identificador:
            self.movimiento, self.paso, self.inicio_movimiento = identificador, -1, desde


    def reposo(self): pass

    def telemetria(self):
        t = dict(fase="Reposo", fase_i=-1, activo=False, error_mm=None, vel_mm_s=None, grip_mm=None, corriente_mA=None, q=[None] * 6, q_obj=[None] * 6, juntas=JUNTAS, temp=self.temp)
        ahora = time.time()
        etapa = None
        fecha_etapa = 0
        try: v = json.loads(VIVO.read_text())
        except (OSError, ValueError): v = None
        if v and ahora - v.get("ts", 0) < 4:
            etapa, fecha_etapa = v.get("phase"), v["ts"]
            t.update(fase=FASES.get(etapa, etapa or "Movimiento"), activo=True)
            a, b = v.get("tcp_mm"), v.get("target_mm")
            if a and b: t["error_mm"] = round(math.dist(a, b), 1)
            if a and self.prev and v["ts"] > self.prev[0]: t["vel_mm_s"] = round(math.dist(a, self.prev[1]) / (v["ts"] - self.prev[0]))
            elif self.prev: t["vel_mm_s"] = self.prev[2]
            if a: self.prev = (v["ts"], a, t["vel_mm_s"])
        try: pv = json.loads((ROOT / "reports/pose_viva.json").read_text())
        except (OSError, ValueError): pv = None
        if pv and ahora - pv.get("ts", 0) < 2:                              # rutas grabadas (ruta.py): encoders en raw -> grados del modelo
            try:
                from mirror_raw_readonly import CAL, to_model; from so101_kin import load_config
                if not hasattr(self, "conv"): self.conv = (load_config(), json.loads(CAL.read_text()))
                q = to_model({**pv["raw"], "gripper": pv["raw"].get("gripper", 2750)}, *self.conv)[:5]
                if pv["ts"] >= fecha_etapa:
                    etapa, fecha_etapa = pv.get("fase", "Ruta"), pv["ts"]
                    t["q"][:5] = [round(math.degrees(float(x)), 1) for x in q]
                    t.update(fase=etapa, activo=True)
            except Exception: pass
        for linea in reversed(cola(TICKS, 2000)[-3:]):                       # cada ciclo: t, etapa, recortado, q_medido(5), q_pedido(5), q_enviado(5) en rad
            c = linea.split(",")
            try:
                if len(c) >= 18 and ahora - float(c[0]) < 4 and (pv is None or float(c[0]) >= pv.get("ts", 0) or ahora - pv.get("ts", 0) >= 2):
                    t["q"][:5] = [round(math.degrees(float(x)), 1) for x in c[3:8]]; t["q_obj"][:5] = [round(math.degrees(float(x)), 1) for x in c[13:18]]; break
            except ValueError: pass
        for linea in reversed(cola(MUESTRAS, 2000)[-3:]):                    # t, etapa, q(5), tcp(3), gripper raw
            c = linea.split(",")
            try:
                if len(c) >= 11 and ahora - float(c[0]) < 6:
                    raw = float(c[10]); t["grip_mm"] = round(0.8 + 14.4 * (3917.8 - raw) * 2 * math.pi / 4096, 1); t["q"][5] = t["grip_mm"]; break
            except ValueError: pass
        if etapa in PASO_BRAZO and fecha_etapa >= self.inicio_movimiento:
            self.paso = max(self.paso, PASO_BRAZO[etapa])
        if ahora - self.ultimo_t > 0.2:
            self.ultimo_t = ahora
            series = ((self.h_err, t["error_mm"]), (self.h_vel, t["vel_mm_s"]))
            for h, x in (*series, *zip(self.h_q, t["q"]), *zip(self.h_q_obj, t["q_obj"])):
                h.append(x)
                del h[:-120]
        t.update(h_err=list(self.h_err), h_vel=list(self.h_vel), h_corr=[],
                 h_q=[list(h) for h in self.h_q], h_q_obj=[list(h) for h in self.h_q_obj],
                 unidades=["°"] * 5 + [" mm"], paso_brazo=self.paso)
        return t


def tablero_fisico(base, occ):
    """la posicion que se ENSENA = lo que ve la camara: identidad de cada pieza segun la partida (base), colocada donde la camara la ve; lo que no esta en el tablero no se dibuja.
    -> (tablero, casillas con una pieza que no se puede identificar)"""
    out = chess.Board(None); faltan, sobran, raras = [], [], []
    for sq in chess.SQUARES:
        p = base.piece_at(sq); v = occ.get(chess.square_name(sq)); c = None if v is None else (chess.WHITE if v == "B" else chess.BLACK)
        if p is not None and c == p.color: out.set_piece_at(sq, p); continue
        if p is not None: faltan.append((sq, p))
        if c is not None: sobran.append((sq, c))
    for sq, c in sobran:
        cand = [x for x in faltan if x[1].color == c]
        if cand:
            m = min(cand, key=lambda x: chess.square_distance(x[0], sq)); faltan.remove(m); out.set_piece_at(sq, m[1])
        else: out.set_piece_at(sq, chess.Piece(chess.PAWN, c)); raras.append(chess.square_name(sq))
    return out, raras


class _Motor:
    nombre = "Stockfish"; nivel = 5
    def cerrar(self): pass


CONFIG = ROOT / "reports/config_partida.json"; ELO_MIN, ELO_MAX = 1350, 2850        # rango de UCI_Elo de Stockfish 14.1


class Espejo(Juego):
    def __init__(self, referencia_tablero=None, estado=None):
        super().__init__(Telemetria(), _Motor()); self.nombre_robot = "Cherry_Bot"
        self.occ = None; self.occ_t = 0; self.mostrar = None; self.inicio = time.time()
        self.referencia_tablero = referencia_tablero
        self.buzon = Buzon()
        self.archivo_estado = estado.resolve() if estado is not None else ESTADO
        if referencia_tablero is not None:
            from ocupacion import usar_referencia
            usar_referencia(referencia_tablero.resolve())
        threading.Thread(target=self._camara, daemon=True).start()

    def _config(self):
        return leer_json(CONFIG)

    @staticmethod
    def _canal_activo(visor):
        pid = visor.get("pid")
        if type(pid) is not int or pid <= 0:
            return False
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            return any(p.endswith(b"control/jugar.py") for p in cmd[:3])
        except OSError:
            return False

    def enviar_orden(self, accion, datos):
        with self.lock:
            st = leer_json(self.archivo_estado)
            visor = st.get("visor", {})
            canal = self._canal_activo(visor)
            if accion == "config":
                if not canal and visor:
                    return dict(ok=False, error="Arranca la partida desde jugar.sh.")
                modo = datos.get("modo", "stockfish")
                if modo not in ("stockfish", "dos") or (modo == "dos" and not canal):
                    return dict(ok=False, error="El modo dos personas necesita --modo_visor.")
                anterior = self._config()
                def nombre(valor, defecto):
                    return " ".join(str(valor or "").split())[:24] or defecto

                datos = dict(datos, nombre=nombre(datos.get("nombre"), "Jugador"),
                             nombre2=nombre(datos.get("nombre2"), "Jugador 2"), modo=modo,
                             elo=max(ELO_MIN, min(ELO_MAX, int(datos.get("elo", anterior.get("elo", 1500))))))
                if not canal:
                    escribir_json(CONFIG, dict(nombre=datos["nombre"], nombre2=anterior.get("nombre2", datos["nombre2"]),
                                               modo="stockfish", elo=datos["elo"], control="opt", ts=time.time()))
                    return dict(ok=True)
            if not canal:
                return dict(ok=False, error="La partida no está recibiendo órdenes del visor.")
            if not isinstance(accion, str):
                return dict(ok=False)
            if accion == "jugada" and datos.get("uci") not in visor.get("legales", []):
                return dict(ok=False, error="Elige una jugada legal del turno actual.")
            if accion == "rendirse" and (datos.get("bando") not in ("w", "b")
                    or (datos["bando"] == "b" and st.get("modo_partida") != "dos")):
                return dict(ok=False)
            if accion == "corona" and datos.get("pieza") not in ("q", "r", "b", "n"):
                return dict(ok=False)
            permitidos = {"partida", "n", "fase_id", "uci", "bando", "pieza", "nombre", "nombre2", "modo", "elo"}
            id_orden = self.buzon.enviar(accion, {k: v for k, v in datos.items() if k in permitidos}, st)
            return dict(ok=bool(id_orden), id=id_orden)

    def _camara(self):
        """lee la camara fija (solo lectura) y guarda la ocupacion cuando dos lecturas seguidas coinciden y el brazo no tapa el tablero"""
        previa = None
        while True:
            time.sleep(0.4)
            try:
                import jugar as J, ocupacion as O
                if self.fase in ("moviendo", "gesto") or self.backend.telemetria()["activo"]: previa = None; continue
                imagen = O.fetch()
                o = O.ocupacion_por_casilla(imagen)[0] if self.referencia_tablero is not None else J.ocupa(imagen)
                if "?" in o.values(): previa = None; continue
                if o == previa: self.occ, self.occ_t = o, time.time()
                previa = o
            except Exception: previa = None

    def _carpetas(self, estado):
        archivadas = estado.get("carpetas", ())
        if archivadas:
            return [PARTIDAS / p for p in archivadas if re.fullmatch(r"[0-9]{8}_[0-9]{6}", p)]
        # Compatibilidad con partidas guardadas antes de asociar el registro al estado.
        out = []
        for c in sorted((p for p in PARTIDAS.glob("2*") if (p / "registro.txt").exists()), reverse=True):
            out.append(c)
            if "continuo la partida guardada" not in "\n".join((c / "registro.txt").read_text(errors="replace").splitlines()[:8]):
                break
        return out[::-1]

    def _filas(self, carpetas):
        filas = {}
        for c in carpetas:
            try:
                with (c / "observaciones.csv").open(newline="") as f:
                    for j in csv.DictReader(f):
                        n = int(j["turno"]) // 2
                        filas[n] = dict(dur=float(j["duracion_s"]), negra=j["jugada"],
                                        ok=not j["resultado"].startswith("FALLO"), detalle=j["resultado"])
            except (OSError, ValueError, KeyError):
                pass
            for linea in cola(c / "revision.jsonl", 400000):
                try:
                    j = json.loads(linea)
                except ValueError:
                    continue
                paso = j["pasos"][-1] if j.get("pasos") else {}
                fin = paso.get("final")
                fila = filas.setdefault(j["turno"] // 2, {})
                fila.update(dur=j.get("duracion_s"), ok=j.get("resultado") == "robot ok",
                            negra=j.get("jugada"), detalle=j.get("detalle"),
                            err_agarre=paso.get("residual_agarre_mm"),
                            err_soltar=round(math.hypot(fin["lado_mm"], fin["fondo_mm"]), 1)
                            if fin and fin.get("calidad", 0) >= .75 else None)
        return filas

    def _leer(self, st, canal):
        b = chess.Board(st.get("fen_inicial", INICIAL_PEONES if st.get("peones") else chess.STARTING_FEN))
        sans, fens, ultima = [], [b.fen()], None
        for san in st.get("jugadas", []):
            try:
                m = b.parse_san(san)
            except ValueError:
                break
            ultima = dict(desde=chess.square_name(m.from_square), hasta=chess.square_name(m.to_square), quien="humano" if b.turn else "robot")
            b.push(m)
            sans.append(san)
            fens.append(b.fen())
        carpetas = self._carpetas(st)
        reg = cola(carpetas[-1] / "registro.txt") if carpetas else []
        fase, aviso, plan, h_san, r_san = "inicio", "", None, "", ""
        self.elo_juego = None
        paso, total, movimiento = 0, 0, None
        coronar = ""                                      # se mantiene en pantalla durante tu turno, hasta que muevas
        for l in reg:
            x = re.sub(r"^\d\d:\d\d:\d\d ", "", l).strip().lstrip("\a").strip()
            if x.startswith("1) CALIBRAR"):
                aviso = "Calibrando la cámara. Deja el tablero vacío."
            elif x.startswith(("2) Coloca", "Coloca las piezas en la POSICION")):
                aviso = "Coloca las piezas en la posición inicial."
            elif x.startswith("no coincide"):
                aviso = "La cámara todavía no ve la posición inicial completa."
            elif x.startswith("Stockfish: ELO "):
                self.elo_juego = int(x.split()[-1])
            elif x.startswith("CORONACION: "):
                coronar = aviso = "Coronación: " + x[12:] + "."
            elif x.startswith("TU TURNO"):
                fase, aviso, plan, paso = "turno_humano", coronar, None, 0
            elif x.startswith("humano: "):
                fase, aviso, h_san, coronar = "pensando", "", x[8:], ""
            elif x.startswith("ROBOT juega "):
                r_san = x.split()[2].rstrip(":")
                plan_path = re.findall(r"([a-h][1-8])->([a-h][1-8]|D:[LR]:[0-9]+)", x)
                paso, total = 0, len(plan_path)
                fase, aviso = "pensando", ""
                if plan_path:
                    src, dst = plan_path[0] if r_san.startswith("O-O") else plan_path[-1]
                    plan = dict(desde=src, hasta=dst, san=r_san) if len(dst) == 2 else None
            elif "MANOS FUERA" in x:
                aviso = "Manos fuera del tablero."
            elif x.startswith("brazo: "):
                fase, aviso = "moviendo", ""
                paso += 1
                try:
                    fecha = time.mktime(time.strptime(carpetas[-1].name[:8] + " " + l[:8], "%Y%m%d %H:%M:%S"))
                except ValueError:
                    fecha = 0
                movimiento = ((carpetas[-1], l), fecha)
            elif x.startswith(("REVISION de la jugada", "VERIFICACION", "tablero final confirmado")):
                fase, plan = "verificando", None
            elif x.startswith("JUGADA INVALIDA: "):
                aviso = "Jugada inválida: " + x[17:]
            elif x.startswith("tablero corregido"):
                aviso = ""
            elif x.startswith(("no reconozco", "ESPERO que", "no muevo", "Movimiento pendiente.")) or "EL ROBOT PARO" in x:
                aviso = x
            if "temperaturas" in x:
                v = dict(re.findall(r"'(\w+)': (\d+)", x))
                if v:
                    self.backend.temp = [int(v[k]) if k in v else None for k in
                        ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
        if movimiento:
            self.backend.nueva_etapa(*movimiento)
        res = st.get("resultado")
        if res is None and b.is_game_over():
            from juego import motivo_fin
            res = dict(marcador=b.result(), motivo=motivo_fin(b))
        visor = st.get("visor", {})
        if canal:
            f = visor.get("fase")
            if f not in ("moviendo", "instalando"):
                fase = f or fase
            elif f == "instalando":
                fase = f
            aviso = visor.get("aviso") or aviso
            if f in ("turno_humano", "turno_operador", "fin", "corona_robot", "corona_humana"):
                plan = None
        elif not juego_en_marcha() and not res:
            aviso = "Arranca la partida en la terminal con jugar.sh."
            fase, plan = "inicio", None
        if res and (not canal or visor.get("fase") not in ("gesto", "recuperacion")):
            fase, plan = "fin", None
        if st.get("aviso_gesto"):
            aviso = st["aviso_gesto"]
        if plan and fase not in ("pensando", "moviendo"):
            plan = None
        if plan and st.get("robot_pendiente"):
            try:
                jugada = b.parse_uci(st["robot_pendiente"])
                plan.update(desde=chess.square_name(jugada.from_square), hasta=chess.square_name(jugada.to_square),
                            pieza=b.piece_at(jugada.from_square).symbol().lower())
            except ValueError:
                pass
        self.board, self.sans, self.fens, self.ultima, self.filas = b, sans, fens, ultima, self._filas(carpetas)
        self.fase, self.aviso, self.plan, self.resultado = fase, aviso, plan, res
        self.ver_san_humano, self.ver_san_robot = h_san, r_san
        self.movimiento_brazo, self.movimientos_brazo = min(paso, total), total
        if carpetas:
            self.t_inicio = time.mktime(time.strptime(carpetas[0].name, "%Y%m%d_%H%M%S"))
        return carpetas

    def snapshot(self):
        with self.lock:
            st = leer_json(self.archivo_estado)
            c = self._config()
            visor = st.get("visor", {})
            canal = self._canal_activo(visor)
            carpetas = self._leer(st, canal)
            self.modo_partida = st.get("modo_partida", "stockfish")
            self.nombre_humano = st.get("nombre", c.get("nombre", "Jugador"))
            self.nombre_robot = st.get("nombre2", "Jugador 2") if self.modo_partida == "dos" else "Cherry_Bot"
            self.promocion = visor.get("promocion") if canal else None
            d = super().snapshot()
            fresco = self.occ is not None and time.time() - self.occ_t < 3
            if self.fase in ("turno_operador", "fin", "corona_humana", "corona_robot", "configurando"):
                self.mostrar = self.board.fen()
            elif self.fase == "moviendo" or d["tele"]["activo"]:
                pass
            elif fresco:
                disp, _ = tablero_fisico(self.board, self.occ)
                self.mostrar = disp.fen()
            else:
                self.mostrar = self.board.fen()
            inicio = self.fase == "configurando" if canal else not visor and c.get("ts", 0) < self.inicio
            d.update(fen=self.mostrar or self.board.fen(), info=self._info(carpetas), canal=canal,
                     tablero_imantado=self.referencia_tablero is not None, control="opt",
                     elo=st.get("elo", c.get("elo", 1500)), elo_juego=self.elo_juego, elo_min=ELO_MIN, elo_max=ELO_MAX,
                     pedir_config=inicio, partida=visor.get("partida") or d["partida"], fase_id=visor.get("fase_id"),
                     orden_ack=visor.get("ack"), orden_pendiente=canal and self.buzon.pendiente(st),
                     legales=visor.get("legales", []) if canal else [], movimiento_brazo=self.movimiento_brazo,
                     movimientos_brazo=self.movimientos_brazo)
            return d

    def _info(self, carpetas):
        clave = tuple(carpetas)
        if clave == getattr(self, "_info_clave", None) and time.time() - self._info_t < 3:
            return self._info_v
        import revision
        from so101_kin import load_config
        cfg = load_config()["board"]
        g = leer_json(ROOT / "reports/precision/tuning/g_piezas.json")
        nombres = ("Base", "Hombro", "Codo", "Muñeca", "Giro")
        orden = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
        v = dict(revision=revision.datos_visor(carpetas), params=[
            ["Casillas", "%g × %g mm" % (cfg["square_x_m"] * 1000, cfg["square_y_m"] * 1000)],
            ["Controlador", "Lazo cerrado"], ["Traslado", "Elevación, giro y descenso"]])
        v["pid"] = [[n, "P%d D%d I%d" % (g[k]["P"], g[k]["D"], g[k]["I"])] for k, n in zip(orden,nombres) if k in g]
        self._info_v, self._info_t, self._info_clave = v, time.time(), clave
        return v
