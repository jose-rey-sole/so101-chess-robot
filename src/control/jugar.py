#!/usr/bin/env python3
"""PARTIDA AUTOMATICA con un solo comando: tu juegas con BLANCAS, el robot con negras (Stockfish).

  ./py.sh control/jugar.py                  # partida completa (32 piezas)
  ./py.sh control/jugar.py --peones         # 8 peones por bando (reyes virtuales a1/a8, no se ponen)
  ./py.sh control/jugar.py --continuar      # sigue la ultima partida sin recalibrar la camara
  ./py.sh control/jugar.py --sin_robot      # prueba el flujo sin mover el brazo (tu haces sus jugadas)

Hace: comprobaciones -> servidor de camaras -> calibra la camara fija con el tablero vacio y los colores con la posicion inicial -> en cada turno lee tu jugada, decide, avisa de riesgos,
mueve (campana.py --mejorado), aparca, suelta el par, verifica el tablero y te pide observaciones. Todo queda en reports/partidas/<fecha>/ (registro.txt, observaciones.csv, fotos)."""
import argparse, csv, json, os, shutil, subprocess, sys, threading, time, urllib.request
from contextlib import ExitStack
from pathlib import Path
import numpy as np, cv2, chess, chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
import partida as P
import cameras
import revision as REV
from confirmaciones import PLAN_NO_DISPONIBLE, confirmar_posiciones, confirmar_tablero
from jugada_invalida import explicar
from visor_canal import CanalPartida, OrdenPartida, REINICIAR, escribir_json, leer_json
from visor.juego import motivo_fin
HE = ROOT / "reports/phase5_handeye"; GAMES = ROOT / "reports/partidas"; EST = ROOT / "reports/partida_estado.json"; UMBRAL = HE / "umbral_color.json"
FEN_PEONES = "k7/pppppppp/8/8/8/8/PPPPPPPP/K7 w - - 0 1"; VIRTUALES = ("a1", "a8")
ALTO_MM = {"pawn": 39, "rook": 44, "knight": 52, "bishop": 54.5, "queen": 55, "king": 63.5}
LIBRE_MM = 45          # altura que la pieza transportada libra con seguridad (la base viaja unos 46-55 mm sobre el tablero)
LOG = None


def say(*t):
    s = " ".join(str(x) for x in t); print(s, flush=True)
    if LOG: LOG.write(time.strftime("%H:%M:%S ") + s + "\n"); LOG.flush()


def ask(msg, opciones=None):
    while True:
        r = input(msg).strip()
        if opciones and "" in opciones and r.lower() in ("s", "si", "sí"): r = ""          # "si" vale lo mismo que Enter
        if LOG: LOG.write(time.strftime("%H:%M:%S ") + msg + " <- " + r + "\n"); LOG.flush()
        if opciones is None or r.lower() in opciones: return r.lower() if opciones else r
        print("   opciones:", ", ".join(o or "Enter" for o in opciones))


def run(args, timeout=600):
    """ejecuta un script del proyecto con py.sh -> (codigo, salida)"""
    p = subprocess.run([str(ROOT / "py.sh"), *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    out = "\n".join(l for l in (p.stdout + "\n" + p.stderr).splitlines() if l.strip() and "Warn" not in l)
    if LOG: LOG.write(f"$ {' '.join(args)}\n{out}\n"); LOG.flush()
    return p.returncode, out


# ------------------------------------------------------------------ camaras
def frame(n=4):
    import ocupacion as O
    return np.mean([O.fetch().astype(np.float32) for _ in range(n) if not time.sleep(0.12)], axis=0).astype(np.uint8)


def servidor():
    """usa el servidor de camaras si ya corre; si no, lo arranca. -> proceso propio o None"""
    def ok():
        try: urllib.request.urlopen("http://127.0.0.1:8766/fixed_raw.jpg", timeout=2).read(); urllib.request.urlopen("http://127.0.0.1:8766/wrist_raw.jpg", timeout=2).read(); return True
        except Exception: return False
    proc = None
    if not ok():
        say("arrancando el servidor de camaras..."); proc = subprocess.Popen([str(ROOT / "py.sh"), "camera_calib/servidor_camaras.py"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            time.sleep(0.5)
            if ok(): break
        else: raise SystemExit("las camaras no responden: revisa los cables USB")
        time.sleep(6)                                                       # la camara fija fija exposicion y balance de blancos
    for c in ("focus_automatic_continuous=0", "focus_absolute=183", "white_balance_automatic=0", "white_balance_temperature=4600"):
        subprocess.run(["v4l2-ctl", "-d", cameras.WRIST_DEV, f"--set-ctrl={c}"], capture_output=True)
    return proc


def rejilla(img, previa):
    """Detecta las esquinas del tablero vacío y las ordena de a8 a h2."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); claro = (((hsv[..., 0] > 20) & (hsv[..., 0] < 65) & (hsv[..., 1] > 60)) * 255).astype(np.uint8); claro = cv2.GaussianBlur(claro, (0, 0), 1.5)
    pts = previa.reshape(-1, 2); lado = np.linalg.norm(np.diff(previa.reshape(7, 7, 2), axis=1), axis=2).mean()
    gris = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)                  # respaldo: con mucha luz las casillas claras salen palidas y la mascara de color falla (27-nov)
    for mapa, m in [(f_, m_) for f_ in (claro, gris) for m_ in (1.5, 2.2, 1.2)]:
        x0, y0 = np.maximum(pts.min(0) - m * lado, 0).astype(int); x1, y1 = np.minimum(pts.max(0) + m * lado, [img.shape[1], img.shape[0]]).astype(int)
        ok, c = cv2.findChessboardCornersSB(mapa[y0:y1, x0:x1], (7, 7), cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            Q = (c.reshape(-1, 2) + [x0, y0]).reshape(7, 7, 2)
            if Q[0, 0, 1] > Q[6, 0, 1]: Q = Q[::-1]
            if Q[0, 0, 0] > Q[0, 6, 0]: Q = Q[:, ::-1]
            referencias = [previa.reshape(7, 7, 2)]
            lateral = ROOT / "vision_yolo/real_nueva/lattice_nueva.npy"
            if lateral.is_file():
                # En esta vista la fila 8 queda a la izquierda y la columna a abajo.
                referencias.append(np.rot90(np.load(lateral).reshape(7, 7, 2), -1))
            def error(rej):
                return min(np.linalg.norm(rej - ref, axis=-1).mean() for ref in referencias)
            ordenada = min((np.rot90(Q, k) for k in range(4)), key=error)
            return np.ascontiguousarray(ordenada, dtype=np.float32)
    return None


def no_vacias(img, L):
    """casillas que NO se ven como papel vacio, SIN usar ninguna foto de referencia: el centro de cada casilla debe ser casi todo de su color (amarillo en las claras, azul en las oscuras)."""
    from verificar_fija import centers
    _, Hh = centers(L); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); h, s = hsv[..., 0], hsv[..., 1]
    claro = (h >= 22) & (h <= 60) & (s > 25); oscuro = (h >= 96) & (h <= 135) & (s > 80); out = {}                # claras palidas con mucha luz: saturacion baja pero tono amarillo
    lat = lambda u, v: (lambda w: w[:2] / w[2])(Hh @ np.array([u, v, 1.0]))
    for f in range(8):
        for r in range(8):
            a = 0.2; q = np.array([lat(f - 1 + a, r - 1 + a), lat(f - a, r - 1 + a), lat(f - a, r - a), lat(f - 1 + a, r - a)], np.int32); m = np.zeros(img.shape[:2], np.uint8); cv2.fillConvexPoly(m, q, 1)
            sq = f"{'abcdefgh'[f]}{8 - r}"; es_oscura = ("abcdefgh".index(sq[0]) + int(sq[1]) - 1) % 2 == 0
            frac = float((oscuro if es_oscura else claro)[m > 0].mean())
            if frac < 0.85: out[sq] = round(frac, 2)
    return out


def usa_red():
    return bool(TURNO.get("vision_red")) or os.environ.get("SO101_VISION_RED") == "1"


def ocupa(img):
    """ocupacion robusta: una casilla marcada ocupada pero que SE VE como papel vacio de su color (foto de referencia desfasada o sombra) cuenta como vacia."""
    if usa_red():                                    # --vision_red: red por casilla de la camara fija
        import vision_red
        return vision_red.ocupa(img)
    import ocupacion as O
    occ, _ = O.ocupacion_por_casilla(img)
    if TURNO.get("fondo_imantado"):
        return occ
    nv = no_vacias(img, np.load(HE / "lattice_fija_px.npy"))
    occ = {k: (v if k in nv else None) for k, v in occ.items()}
    for k, frac in nv.items():                                             # pieza invisible para la resta de fondo (blanca saturada sobre casilla muy clara): la casilla NO se ve como papel
        if occ[k] is None and frac < 0.15: occ[k] = "B" if lum_casilla(img, k) > O.umbral_color() else "N"
    return occ


def ocupa_para_confirmar(img):
    if TURNO.get("fondo_imantado"):
        from ocupacion import validar_encuadre_imantado
        validar_encuadre_imantado(img)
    return ocupa(img)


def lum_casilla(img, sq):
    """luminosidad mediana (L) del centro de la casilla"""
    from verificar_fija import centers
    C, _ = centers(np.load(HE / "lattice_fija_px.npy")); u, v = np.array(C[(sq[0], int(sq[1]))]).astype(int)
    return float(np.median(cv2.cvtColor(img[v - 25:v + 25, u - 25:u + 25], cv2.COLOR_BGR2LAB)[..., 0]))


def calibrar_vacio(carpeta, auto=False):
    if auto: say("\n1) CALIBRAR: deja el tablero COMPLETAMENTE VACIO y retira las manos (sigo solo)...")
    while True:
        if auto: vigilar((), lambda o, q, img: True if q >= 3 else None, solo_movimiento=True)
        else: ask("\n1) CALIBRAR: deja el tablero COMPLETAMENTE VACIO, sin sombras de manos, y pulsa Enter... ")
        img = frame(8); L = rejilla(img, np.load(HE / "lattice_fija_px.npy"))
        if L is None: say("   no veo las 49 esquinas del tablero: ¿hay algo encima, un reflejo, o se movio mucho la camara?"); continue
        sucias = no_vacias(img, L)
        if sucias: say(f"   el tablero NO esta vacio (o hay sombra/reflejo): revisa {sorted(sucias)[:20]}{' ...' if len(sucias) > 20 else ''}. Quita TODAS las piezas."); continue
        shutil.copy(HE / "lattice_fija_px.npy", carpeta / "lattice_anterior.npy"); shutil.copy(HE / "tablero_vacio.png", carpeta / "vacio_anterior.png")
        np.save(HE / "lattice_fija_px.npy", L); cv2.imwrite(str(HE / "tablero_vacio.png"), img); cv2.imwrite(str(carpeta / "tablero_vacio.png"), img)
        import ocupacion as O
        occ, _ = O.ocupacion_por_casilla(frame()); falsas = [k for k, v in occ.items() if v]
        if falsas: say(f"   con el tablero vacio veo piezas en {falsas}: la luz parpadea o algo se movio. Repito."); continue
        say("   camara calibrada: las 64 casillas se ven vacias"); return


def inicial_con_red(board, carpeta, virtuales):
    say("\nColoca las piezas en la POSICION INICIAL (blancas = filas 1-2) y retira las manos (sigo solo)...")
    aviso = una_vez()

    def ev(occ, quieto, imagen):
        d = distintas(board, occ, virtuales, ())
        if not d and quieto >= 2.0:
            return True
        if d and quieto >= 4:
            aviso(f"   no coincide (esperado, visto): {d}")
        return None

    _, _, img = vigilar(virtuales, ev)
    cv2.imwrite(str(carpeta / "posicion_inicial.png"), img)
    say("   posicion inicial vista por la red: las 64 casillas coinciden")


def calibrar_colores(board, carpeta, virtuales, auto=False, inicial_confirmada=False):
    if usa_red():
        return inicial_con_red(board, carpeta, virtuales)
    import ocupacion as O
    if auto: say("\n2) Coloca las piezas en la POSICION INICIAL, centradas (blancas = filas 1-2), y retira las manos (sigo solo)...")
    while True:
        if auto: vigilar(virtuales, lambda o, q, img: True if q >= 4 else None, solo_movimiento=inicial_confirmada)
        else: ask("\n2) Coloca las piezas en la POSICION INICIAL, centradas (blancas abajo, lejos del robot en la imagen = filas 1-2) y pulsa Enter... ")
        img = frame(8); esp = {k: v for k, v in P.ocupacion_esperada(board).items() if k not in virtuales}
        occ, det = O.ocupacion_por_casilla(img); lum = O.luminosidades(img)
        nv = {} if TURNO.get("fondo_imantado") else no_vacias(img, np.load(HE / "lattice_fija_px.npy"))
        for k, frac in nv.items():                                          # pieza que la resta de fondo no ve (saturada): la casilla no parece papel
            if not occ[k] and frac < 0.15: occ[k] = "?"; lum[k] = lum_casilla(img, k)
        faltan = [k for k, v in esp.items() if v and not occ[k]]; sobran = [k for k, v in esp.items() if not v and occ[k]]
        b = [lum[k] for k, v in esp.items() if v == "B" and occ[k]]; n = [lum[k] for k, v in esp.items() if v == "N" and occ[k]]
        if not inicial_confirmada and (faltan or len(sobran) > 3): say(f"   no coincide: faltan piezas en {faltan or '-'}; veo piezas de mas en {sobran or '-'}. Revisa y centra."); continue
        if inicial_confirmada:
            b = [lum_casilla(img, k) for k, v in esp.items() if v == "B"]
            n = [lum_casilla(img, k) for k, v in esp.items() if v == "N"]
            say("   posicion inicial confirmada por el operador; no se compara ocupacion con el fondo antiguo")
        lo, hi = float(np.percentile(n, 95)), float(np.percentile(b, 5))
        if hi - lo < 15: say(f"   no distingo bien los colores (claras >= {hi:.0f}, oscuras <= {lo:.0f}): mejora la luz."); continue
        UMBRAL.write_text(json.dumps(dict(umbral=(lo + hi) / 2, claras_min=hi, oscuras_max=lo))); cv2.imwrite(str(carpeta / "posicion_inicial.png"), img)
        say(f"   colores calibrados: oscuras <= {lo:.0f} < umbral {(lo + hi) / 2:.0f} < {hi:.0f} <= claras" + (f" | aviso: casillas de mas por perspectiva {sobran}" if sobran else "")); return


# ------------------------------------------------------------------ modo automatico (sin teclado): la camara decide
MOV_FRAC = 0.002          # fraccion de pixeles del tablero (imagen suavizada, cambio > 25) entre dos lecturas a partir de la cual hay movimiento; ruido de la camara quieta: 0


def zona_tablero(forma):
    """mascara del tablero ampliado (incluye por donde asoman las piezas altas y entran las manos)."""
    if usa_red():
        import vision_red
        return vision_red.zona(forma)
    pts = np.load(HE / "lattice_fija_px.npy").reshape(-1, 2); c = pts.mean(0); m = np.zeros(forma[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull((c + 1.6 * (pts - c)).astype(np.int32)), 1); return m > 0


def vigilar(virtuales, evaluar, *, solo_movimiento=False, intervalo=0.25, fotogramas_nuevos=False, observar=None, antes_de_leer=None):
    """Evalua el tablero quieto. Durante la calibracion inicial aun no hay un fondo vigente."""
    import ocupacion as O
    prev = None; ultima = None; t0 = None; zona = None; jpeg_anterior = None
    if fotogramas_nuevos:
        from servo_hibrido import foto
    while True:
        if antes_de_leer is not None:
            antes_de_leer()
        if fotogramas_nuevos:
            img, jpeg = foto("fixed")
            if jpeg == jpeg_anterior:
                time.sleep(intervalo)
                continue
            jpeg_anterior = jpeg
        else:
            img = O.fetch()
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2); zona = zona_tablero(img.shape) if zona is None else zona
        movido = prev is not None and float((np.abs(g - prev)[zona] > 25).mean()) > MOV_FRAC
        primera = prev is None; prev = g
        if movido or primera: t0 = None; time.sleep(intervalo); continue
        occ = {} if solo_movimiento else {**ocupa(img), **{q: None for q in virtuales}}
        if occ != ultima or t0 is None: ultima = occ; t0 = time.time()
        quieto = time.time() - t0
        r = evaluar(occ, quieto, img)
        if observar is not None:
            observar(img, quieto, r)
        if r is not None: return r, occ, img
        time.sleep(intervalo)


def una_vez():
    """imprime un mensaje solo cuando cambia (para no llenar la pantalla mientras se espera)."""
    ult = [None]
    def f(msg):
        if msg != ult[0]: say(msg); ult[0] = msg
    return f


def distintas(b, occ, virtuales, ignorar):
    e = esperada(b, virtuales); return {k: (e[k], occ[k]) for k in e if e[k] != occ[k] and k not in ignorar}


def esperar_jugada(b, virtuales, ignorar, auditoria=None, referencia=None, *, antes_de_leer=None):
    aviso = una_vez()
    invalida = [None]                                   # ultimo aviso de jugada invalida en pantalla
    rapido = TURNO.get("vision_hibrida") is not None
    temporal = None
    excluidas = set(virtuales) | set(ignorar)
    if referencia is not None:
        from vision_temporal import CambiosTablero, inferir_cambio
        temporal = CambiosTablero(np.load(HE / "lattice_fija_px.npy"), referencia)

    def ev(occ, quieto, imagen):
        minimo = TURNO.get("quieto_jugada", 2.5)
        if quieto < (max(.35, minimo) if temporal is not None else minimo): return None
        if temporal is not None:
            medida = temporal.medir(imagen)
            cambio = inferir_cambio(b, medida, occ, excluidas)
            exacta, _ = inferir(b, occ, virtuales, exacta=True)
            if exacta is not None and (cambio is None or cambio == exacta):
                return exacta
            if quieto >= 6 and distintas(b, occ, virtuales, ignorar) and (exacta is not None or not medida or max(medida.values()) >= .22):
                return False
            return None
        cand = sorted(((len(distintas(c, occ, virtuales, ignorar)), i, m) for i, (m, c) in enumerate(
            [(None, b)] + [(m, (lambda c, m: (c.push(m), c)[1])(b.copy(), m)) for m in b.legal_moves if m.promotion in (None, chess.QUEEN)])), key=lambda x: x[:2])
        (e1, _, m1), (e2, _, _) = cand[0], cand[1]
        if m1 is not None and e2 > e1 and (e1 == 0 or (not rapido and not usa_red() and e1 == 1 and quieto >= 8)): return m1
        cambios = distintas(b, occ, virtuales, ignorar)
        if invalida[0] and not cambios:
            say("   tablero corregido: sigue siendo tu turno")
            invalida[0] = None
        motivo = explicar(b, cambios) if quieto >= 3 else None
        if motivo:
            if motivo != invalida[0]:
                say(f"\a   JUGADA INVALIDA: {motivo}")
                invalida[0] = motivo
        elif quieto >= 6 and not invalida[0] and (m1 is not None or usa_red() and cambios): aviso(f"   no reconozco la jugada (cambios: {cambios}): centra las piezas")
        return None
    observar = None
    if auditoria is not None:
        desde = 0.0
        muestras = 0
        def observar(img, quieto, jugada):
            nonlocal desde, muestras
            if jugada is None:
                if quieto < 1 or muestras >= 2 or time.monotonic() < desde:
                    return
                desde = time.monotonic() + 2
            try:
                nombre = f"{b.ply():03d}_{muestras}.jpg"
                if not cv2.imwrite(str(auditoria / nombre), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError("no se pudo escribir el fotograma")
                registro = dict(foto=nombre, fen=b.fen(), virtuales=virtuales,
                                actual=jugada.uci() if jugada else None)
                with (auditoria / "muestras.jsonl").open("a") as f:
                    f.write(json.dumps(registro) + "\n")
            except (OSError, cv2.error) as exc:
                aviso(f"   auditoría YOLO: {exc}")
            muestras += 1 if jugada is None else 0
    return vigilar(virtuales, ev, intervalo=.10 if rapido else .25, fotogramas_nuevos=rapido,
                   observar=observar, antes_de_leer=antes_de_leer)[0]


def esperar_tablero(b, virtuales, ignorar, *, con_imagen=False):
    """hasta que el tablero coincida con la posicion. Casillas ocupadas 'de mas' (perspectiva de piezas altas, max. 2) se aceptan tras 15 s quietas; una pieza que FALTA nunca. -> casillas a ignorar"""
    aviso = una_vez()
    def ev(occ, quieto, imagen):
        d = distintas(b, occ, virtuales, ignorar)
        if not d and quieto >= 2.0: return set(ignorar)
        if d and quieto >= 15 and len(d) <= 2 and all(v[0] is None for v in d.values()): say(f"   acepto como falsas lecturas: {sorted(d)}"); return set(ignorar) | set(d)
        if d and quieto >= 4: aviso(f"   ESPERO que el tablero quede correcto. Diferencias (esperado, visto): {d}")
        return None
    excluidas, _, imagen = vigilar(virtuales, ev)
    return (excluidas, imagen) if con_imagen else excluidas


def verificar_al_aparcar(tablero, virtuales, ignorar, inicio, detener, fotos, *, estable_s=2.0):
    """Aprovecha la retirada hacia PARK si el tablero ya se ve completo."""
    import ocupacion as O

    pose = ROOT / "reports/pose_viva.json"
    coincide_desde = None
    jpeg_anterior = None
    if estable_s < 1:
        from servo_hibrido import foto
    while not detener.wait(min(.25, estable_s / 2)):
        try:
            ruta = json.loads(pose.read_text())
            if ruta.get("fase") != "play a park" or ruta.get("ts", 0) < max(inicio, time.time() - 1):
                coincide_desde = None
                continue
            if estable_s < 1:
                imagen, jpeg = foto("fixed")
                if jpeg == jpeg_anterior:
                    continue
                jpeg_anterior = jpeg
            else:
                imagen = O.fetch()
            coincide = not distintas(tablero, ocupa(imagen), virtuales, ignorar)
        except (OSError, RuntimeError, ValueError, cv2.error):
            coincide = False
        if not coincide:
            coincide_desde = None
            continue
        ahora = time.monotonic()
        if coincide_desde is None:
            coincide_desde = ahora
        elif ahora - coincide_desde >= estable_s:
            fotos.append(imagen)
            return


def avisar_y_esperar(virtuales, referencia, ignorar=(), segundos=6, *, preparado=None):
    """antes de mover el brazo: espera `segundos` sin movimiento de manos sobre el tablero (sin verificar ocupacion)."""
    import ocupacion as O
    prev = None; zona = None; t0 = None; dicho = False
    while True:
        img = O.fetch(); g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2); zona = zona_tablero(img.shape) if zona is None else zona
        movido = prev is None or float((np.abs(g - prev)[zona] > 25).mean()) > MOV_FRAC; prev = g
        if movido:
            t0 = None
        else:
            if t0 is None: t0 = time.time()
            if not dicho:
                say(f"\a   >>> MANOS FUERA: {segundos} s antes de mover <<<")
                dicho = True
            if time.time() - t0 >= segundos and (preparado is None or preparado()): return
        time.sleep(0.25)


# ------------------------------------------------------------------ fuerza del motor (se elige en el visor)
CONFIG = ROOT / "reports/config_partida.json"; ELO_APLICADO = [None]


def aplicar_elo(eng):
    """lee el ELO elegido en el visor (si hay) y lo aplica a Stockfish; se consulta antes de cada jugada del robot."""
    try: elo = int(json.loads(CONFIG.read_text())["elo"])
    except Exception: return
    o = eng.options.get("UCI_Elo")
    if o is None: return
    elo = max(o.min, min(o.max, elo))
    if elo != ELO_APLICADO[0]:
        eng.configure({"UCI_LimitStrength": True, "UCI_Elo": elo}); ELO_APLICADO[0] = elo; say(f"Stockfish: ELO {elo}")


def guardar_estado_estricto(st, destino):
    """Persistir la eleccion antes de anunciar/mover, sin dejar JSON parcial."""
    destino = Path(destino)
    temporal = destino.with_suffix(destino.suffix + ".tmp")
    temporal.write_text(json.dumps(st, indent=1))
    temporal.replace(destino)


def elegir_primera_jugada(eng, tablero, st, destino, *, rapido=False, raiz=None):
    """Una sola respuesta de Stockfish por posicion; error o reinicio conserva la primera."""
    fen = tablero.fen()
    pendiente = st.get("robot_pendiente")
    if pendiente:
        if st.get("robot_pendiente_fen", fen) != fen:
            raise RuntimeError("La jugada pendiente pertenece a otra posicion: revisar estado; no elijo otra jugada")
        try:
            move = tablero.parse_uci(pendiente)
        except ValueError as exc:
            raise RuntimeError("La primera jugada guardada ya no es legal: revisar estado; no consulto otra a Stockfish") from exc
        if raiz is not None and move not in raiz:
            raise RuntimeError("La primera jugada guardada no coincide con el modo actual; no la sustituyo")
    else:
        candidatos = list(raiz if raiz is not None else tablero.legal_moves)
        move = eng.play(tablero, chess.engine.Limit(time=.15 if rapido else .5), root_moves=candidatos).move
        if move is None or move not in candidatos:
            raise RuntimeError("Stockfish no devolvio una jugada valida; no hago una segunda eleccion")
        st["robot_pendiente"] = move.uci()
    st["robot_pendiente_fen"] = fen
    guardar_estado_estricto(st, destino)
    say(f"   Stockfish: {move.uci()} ({'primera eleccion conservada' if pendiente else 'primera eleccion fijada'})")
    return move


def elegir_jugada_pantalla(tablero, st, canal, excluidas, *, raiz=None, aviso=""):
    if st.get("robot_pendiente"):
        if st.get("robot_pendiente_fen", tablero.fen()) != tablero.fen():
            raise RuntimeError("La jugada de la pantalla guardada pertenece a otra posición")
        m = tablero.parse_uci(st["robot_pendiente"])
        say(f"   Jugada de la pantalla conservada · {m.uci()}")
        return m
    legales = [m.uci() for m in (raiz if raiz is not None else tablero.legal_moves) if m.uci() not in excluidas]
    if not legales:
        raise RuntimeError("El brazo agotó las jugadas disponibles para esta posición")
    canal.fase("turno_operador", aviso=aviso or "Elige tu jugada en la pantalla.", legales=legales)
    say("TURNO DE LA PANTALLA")
    while True:
        uci = canal.esperar("jugada").get("uci")
        if uci in legales:
            m = tablero.parse_uci(uci)
            st.update(robot_pendiente=m.uci(), robot_pendiente_fen=tablero.fen())
            canal.fase("pensando", aviso="Preparando la jugada…")
            return m
        canal.fase("turno_operador", aviso="La jugada no es legal para este turno.", legales=legales)


def guardar_final(tablero, st, carpeta, marcador, motivo):
    st["resultado"] = dict(marcador=marcador, motivo=motivo)
    partida = chess.pgn.Game.from_board(tablero)
    partida.headers["White"] = st.get("nombre", "Jugador")
    partida.headers["Black"] = st.get("nombre2", "Jugador 2") if st.get("modo_partida") == "dos" else "Cherry_Bot"
    partida.headers["Result"] = marcador
    (carpeta / "partida.pgn").write_text(str(partida) + "\n")
    guardar_estado_estricto(st, EST)
    say(f"FIN: {marcador} ({motivo})")


def esperar_nueva(canal):
    canal.fase("fin")
    try:
        canal.esperar("nueva")
    except OrdenPartida as exc:
        if exc.orden["orden"] == "nueva":
            return REINICIAR
        raise


def confirmar_coronacion(canal, st):
    from servo_hibrido import foto

    cambio = st["coronacion_pendiente"]
    aviso = ""
    while True:
        canal.fase("corona_robot", aviso=aviso, promocion=cambio)
        canal.esperar("cambiada")
        try:
            img = confirmar_tablero({cambio["hasta"]: "N"}, lambda: foto("fixed"), ocupa_para_confirmar)
            st.pop("coronacion_pendiente")
            guardar_estado_estricto(st, EST)
            return img
        except RuntimeError:
            aviso = "La cámara aún no ve la pieza negra en esa casilla."


def ejecutar_gesto(gesto, canal, st):
    mensajes = {"saludo": "Cherry_Bot está saludando.", "gana": "Cherry_Bot está celebrando.",
                "pierde": "Cherry_Bot se despide.", "come_dama": "Cherry_Bot celebra la captura de la dama.",
                "le_comen_dama": "Cherry_Bot reacciona a la captura de su dama.", "reposo": "El brazo vuelve a reposo."}
    if canal:
        canal.fase("gesto", aviso=mensajes[gesto])
    say(mensajes[gesto])
    try:
        velocidad = "0.3" if gesto == "reposo" else "1"        # 8-dic, pedido: bailes a la velocidad maxima
        rc, salida = run(["control/gestos.py", gesto, "--go", "--velocidad", velocidad, "--desde-partida"], 150)
    except (OSError, subprocess.SubprocessError) as exc:
        rc, salida = 1, str(exc)
    if rc:
        detalle = (salida.splitlines() or ["El gesto no terminó."])[-1]
        st["aviso_gesto"] = f"Gesto interrumpido. Revisa el brazo y recupera PARK. {detalle}"
        guardar_estado_estricto(st, EST)
        raise RuntimeError(st["aviso_gesto"])


def mantener_aviso_gesto(canal, mensaje):
    say(mensaje)
    if canal:
        canal.fase("recuperacion", aviso=mensaje)
        try:
            while True:
                time.sleep(.5)
        except KeyboardInterrupt:
            pass
    return 1


# ------------------------------------------------------------------ partida
def leer(virtuales):
    import ocupacion as O
    return {**ocupa(frame()), **{s: None for s in virtuales}}


def esperada(b, virtuales): return {**P.ocupacion_esperada(b), **{s: None for s in virtuales}}


def plan_jugada(tablero, jugada, descarte):
    casillas = iter(range(min(descarte, 14), 15))
    return P.plan_robot(tablero, jugada, lambda: f"D:L:{next(casillas)}")


def posiciones_del_turno(tablero, virtuales, pasos):
    """Posiciones visibles antes y después de cada paso de una misma jugada."""
    posicion = esperada(tablero, virtuales)
    posiciones = [posicion]
    for src, dst, _, color in pasos:
        posicion = {**posicion, src: None}
        if dst in posicion:
            posicion[dst] = "B" if color == chess.WHITE else "N"
        posiciones.append(posicion)
    return posiciones


def recuperar_turno(tablero, virtuales, pasos):
    from servo_hibrido import foto

    say("   Recuperando el par en PARK. Manos fuera del brazo.")
    while True:
        rc, salida = aparcar(soltar=False, solo_en_park=True)
        if not rc:
            break
        say("   " + (salida.splitlines() or ["No se confirmó la pose PARK."])[-1])
        if ask("   [Enter] comprobar PARK de nuevo | [q] salir: ", ("", "q")) == "q":
            raise KeyboardInterrupt

    posiciones = posiciones_del_turno(tablero, virtuales, pasos)
    while True:
        try:
            hechos, _ = confirmar_posiciones(posiciones, lambda: foto("fixed"), ocupa_para_confirmar)
            if hechos:
                say(f"   Recuperados {hechos} de {len(pasos)} pasos de la jugada guardada.")
            return hechos
        except RuntimeError as exc:
            say(f"   {exc}. Espero una nueva lectura del tablero.")


def inferir(b, obs, virtuales, *, exacta=False):
    cand = []
    for m in [None] + [m for m in b.legal_moves if m.promotion in (None, chess.QUEEN)]:
        c = b.copy()
        if m: c.push(m)
        e = esperada(c, virtuales); cand.append((sum(e[k] != obs[k] for k in e), m))
    cand.sort(key=lambda x: x[0])
    if len(cand) < 2:
        return None, "no quedan jugadas legales"
    (e1, m1), (e2, _) = cand[:2]
    dif = {k: (esperada(b, virtuales)[k], obs[k]) for k in obs if esperada(b, virtuales)[k] != obs[k]}
    if m1 is None: return None, f"veo el tablero igual que antes (cambios: {dif or 'ninguno'})"
    if e1 > (0 if exacta else 3) or e2 - e1 < 1: return None, f"no encaja con claridad. Casillas que cambiaron (esperado, visto): {dif}"
    return m1, ""


def riesgos(b, pasos):
    """piezas altas junto al camino de cada movimiento del brazo (que la pieza transportada podria golpear), y piezas sin validar."""
    from chess_board import Board; from so101_kin import load_config
    bd = Board(load_config(), "black"); av = []; c = b.copy()
    for src, dst, tipo, _ in pasos:
        if tipo != "pawn": av.append(f"{src}: agarre de '{tipo}' NO validado")
        a = bd.square_center(src)[:2] * 1000; z = (bd.discard_slot("left", int(dst.split(":")[2]))[:2] if dst.startswith("D:") else bd.square_center(dst)[:2]) * 1000
        for sq, pz in c.piece_map().items():
            n = chess.square_name(sq)
            if n in (src, dst) or n in VIRTUALES and len(c.piece_map()) <= 18: continue
            nom = P.NOMBRE[pz.piece_type]
            if ALTO_MM[nom] <= LIBRE_MM: continue
            p = bd.square_center(n)[:2] * 1000; t = np.clip(np.dot(p - a, z - a) / max(np.dot(z - a, z - a), 1e-9), 0, 1)
            if np.linalg.norm(a + t * (z - a) - p) < 24: av.append(f"{src}->{dst}: pasa junto a '{nom}' en {n} ({ALTO_MM[nom]:.0f} mm), puede golpearla")
        for punto, casilla in ((a, src), (z, dst)):                      # al bajar a agarrar o soltar: el gripper pasa cerca de las vecinas altas
            for sq, pz in c.piece_map().items():
                n = chess.square_name(sq); nom = P.NOMBRE[pz.piece_type]
                if n in (src, dst) or (n in VIRTUALES and len(c.piece_map()) <= 18) or ALTO_MM[nom] <= LIBRE_MM: continue
                if np.linalg.norm(bd.square_center(n)[:2] * 1000 - punto) < 36: av.append(f"{casilla}: '{nom}' alta pegada en {n}, el gripper puede rozarla")
        pm = c.remove_piece_at(chess.parse_square(src))
        if not dst.startswith("D:"): c.set_piece_at(chess.parse_square(dst), pm)
    return av


def temperaturas():
    from mirror_raw_readonly import Bus, IDS
    from so101_kin import load_config
    bus = Bus(load_config()["real_robot"]["port"])
    try: return {n: bus.r1(i, 63) for n, i in IDS.items()}
    finally: bus.close()


def temperatura_hombro_confirmada():
    from mirror_raw_readonly import Bus, IDS
    from so101_kin import load_config
    from ruta import confirmada

    bus = Bus(load_config()["real_robot"]["port"])
    try:
        return confirmada(lambda i: bus.r1(i, 63), IDS["shoulder_lift"], 55)
    finally:
        bus.close()


def abrir_gripper():
    from random_squares import Driver; from so101_kin import load_config
    d = Driver(load_config()["real_robot"]["port"])
    try: d.setup(6, 12, 600, 250); d.goal(6, 2600); d.torque_on(6); time.sleep(1.5)
    finally: d.close()


def aparcar(soltar=True, agil=False, *, solo_en_park=False):
    return run(["control/go_park.py", "--go", *(["--release"] if soltar else []),
                *(["--agil"] if agil else []), *(["--solo_en_park"] if solo_en_park else [])], 90)


def comprobar(pasos):
    """simula cada paso SIN mover: -> (todo alcanzable, lista de textos)."""
    out_ = []; ok = True
    for src, dst, tipo, color in pasos:
        rc, out = run(["control/campana.py", src, dst, "--pieza", tipo, "--rapido", "--negras", "--vecinos", "--color_pieza", "N" if color == chess.BLACK else "B", "--mejorado", "--solo_simular"], 400)
        fin = [l for l in out.splitlines() if l.startswith("[")]; t = fin[-1] if fin else (out.splitlines() or ["sin salida"])[-1][:200]
        bien = rc == 0 and "simulacion OK" in out; ok &= bien; out_.append(("" if bien else "NO SE PUEDE: ") + t)
        if bien and tipo != "pawn":
            import re
            h = re.search(r"altura libre (\d+) mm", out)
            if h and int(h.group(1)) < 42: out_.append(f"{src}->{dst}: la {tipo} solo sube {h.group(1)} mm: puede arrastrar peones (39 mm) por el camino")
    return ok, out_


def descarte_libre(idx, lado="left"):
    """la casilla de descarte se ve igual que en la foto del tablero vacio (no hay ninguna pieza dejada alli)"""
    import ocupacion as O
    from chess_board import Board; from so101_kin import load_config; from verificar_fija import centers
    bd = Board(load_config(), "black"); C, _ = centers(np.load(HE / "lattice_fija_px.npy"))
    H, _ = cv2.findHomography(np.float32([bd.square_center(f"{q[0]}{q[1]}")[:2] * 1000 for q in C]), np.float32([C[q] for q in C]))
    u, v = cv2.perspectiveTransform(np.float32([[bd.discard_slot(lado, idx)[:2] * 1000]]), H)[0, 0].astype(int)
    img = frame(); ref = cv2.imread(str(O.REF)); bm = O.board_mask(img.shape); blur = lambda x: cv2.GaussianBlur(x, (0, 0), 2).astype(np.float32) + 8.0
    lr = np.log(blur(img) / blur(ref)); lr -= np.median(lr[bm], axis=0); d = np.sqrt((lr ** 2).sum(-1)) * 100.0 / 3.0 * 1.7
    return float((d[v - 40:v + 40, u - 40:u + 40] > 22).mean()) < 0.12


def destinos_descarte(dst):
    """casillas de descarte libres en orden de preferencia: la que toca, las siguientes y anteriores del mismo lado, y despues el otro lado del tablero"""
    _, lado0, i0 = dst.split(":"); i0 = int(i0); otro = "R" if lado0 == "L" else "L"
    orden = [(lado0, i) for i in [*range(i0, 15), *range(0, min(i0, 15))]] + [(otro, i) for i in range(15)]
    return [f"D:{l}:{i}" for l, i in orden if descarte_libre(i, "left" if l == "L" else "right")]


# opciones de cada turno del robot: controlador (se elige en el visor) y turno rapido (--turno_rapido)
CONTROLES = {"opt": "actual + trayectoria optimizada", "simple": "actual sin optimizar"}
TURNO = dict(control="opt", rapido=False, centrado_rapido=False, play=True, arco=False)


def preparar_magnetico(pasos, ocupacion):
    """Los avances simples de peón usan el perfil rápido si la geometría lo permite."""
    if not TURNO.get("magnetico") or len(pasos) != 1:
        return None
    src, dst, tipo, color = pasos[0]
    if (tipo != "pawn" or color != chess.BLACK or len(src) != 2 or len(dst) != 2
            or src[0] != dst[0] or int(src[1]) - int(dst[1]) != 1 or dst in ocupacion):
        return None
    from ciclo_magnetico import Ciclo
    try:
        ciclo = Ciclo(origen=src, destino=dst, ocupacion=ocupacion)
        ciclo.simular()
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        say(f"   Perfil imantado fuera de margen para {src} → {dst}: {exc}")
        return None
    return ciclo


def leer_control():
    try: c = json.loads(CONFIG.read_text()).get("control", "opt")
    except Exception: c = "opt"
    return c if c in CONTROLES else "opt"


def extras():
    return (["--sin_optimizar"] if TURNO["control"] == "simple" else []) + (["--turno_rapido"] if TURNO["rapido"] else []) + (["--centrado_rapido"] if TURNO["centrado_rapido"] else []) + (["--via_play"] if TURNO["play"] else [])


def args_arco(src, dst, tipo, color, ocupacion, *, paso_unico=True):
    """Activa los 6 pasos (arco continuo) y PBVS+IBVS (--vision_hibrida) para todas las jugadas y piezas."""
    hibrido = TURNO.get("vision_hibrida")
    if TURNO.get("centrar_casilla"):
        return ["--arco_continuo", "--centrar_casilla", "--ocupacion", json.dumps({sq: p for sq, p in ocupacion.items() if sq != src}),
                *(["--vision_hibrida", str(hibrido)] if hibrido else []),
                *(["--soltar_en_park"] if hibrido and dst.startswith("D:") else []),
                *(["--sin_centrado"] if TURNO.get("sin_centrado") else []),
                *(["--ibvs_ficha"] if TURNO.get("ibvs_ficha") else []),
                *(["--ibvs_general", str(TURNO["ibvs_general"])] if TURNO.get("ibvs_general") else [])]
    if not (TURNO["arco"] or hibrido):
        return []
    modelo = ROOT / "reports/centrado/modelo.json"
    try:
        calibrados = json.loads(modelo.read_text())["alturas_ref_mm"]
    except (OSError, ValueError, KeyError):
        return []
    if tipo not in calibrados:
        return []
    vecinos = {sq: pieza for sq, pieza in ocupacion.items() if sq != src}
    return ["--arco_continuo", "--ocupacion", json.dumps(vecinos),
            *(["--vision_hibrida", str(hibrido)] if hibrido else [])]


def actualizar_ocupacion(ocupacion, src, dst, tipo):
    ocupacion.pop(src, None)
    if ":" not in dst:
        ocupacion[dst] = tipo


def comprobar_alcance_operador(pasos, ocupacion):
    """Comprueba la cinemática nominal de todos los pasos de una elección de la pantalla."""
    ocupacion = dict(ocupacion)
    for src, dst, pieza, color in pasos:
        rc, _ = run(["control/campana.py", src, dst, "--pieza", pieza, "--negras", "--vecinos",
                     "--color_pieza", "B" if color else "N", "--mejorado", *extras(),
                     *args_arco(src, dst, pieza, color, ocupacion), "--solo_simular"])
        if rc:
            return False
        actualizar_ocupacion(ocupacion, src, dst, pieza)
    return True


def alcanzable(pasos, ocupacion=None):
    """ANTES de anunciar la jugada: comprueba en simulacion (sin mover) que el brazo puede hacer todos los pasos; en capturas fija una casilla de descarte con recorrido."""
    cache = json.loads((ROOT / "reports/campana_cache.json").read_text()) if (ROOT / "reports/campana_cache.json").exists() else {}
    ocupacion = dict(ocupacion or {})
    TURNO.pop("seleccion_hibrida", None)
    TURNO["plan_magnetico"] = preparar_magnetico(pasos, ocupacion)
    if TURNO["plan_magnetico"] is not None:
        return True
    for k, (src, dst, tipo, color) in enumerate(pasos):
        dsts = destinos_descarte(dst)[:6] if dst.startswith("D:") else [dst]
        for d_ in dsts:
            arco = args_arco(src, d_, tipo, color, ocupacion, paso_unico=len(pasos) == 1)
            if not arco and not d_.startswith("D:") and f"{src}-{d_}-mej{'' if tipo == 'pawn' else '-' + tipo}{'-simple' if TURNO['control'] == 'simple' else ''}{'-play' if TURNO['play'] else ''}" in cache: break
            medir = ["--medir_preagarre"] if "--vision_hibrida" in arco else []
            rc, out = run(["control/campana.py", src, d_, "--pieza", tipo, "--rapido", "--negras", "--vecinos", "--color_pieza", "N" if color == chess.BLACK else "B", "--mejorado", *extras(), *arco, *medir, "--solo_simular"], 400)
            if rc == 0 and "simulacion OK" in out:
                for linea in out.splitlines():
                    if linea.startswith("SELECCION_ARCO "):
                        TURNO["seleccion_hibrida"] = (src, d_, linea.split(" ", 1)[1])
                pasos[k] = (src, d_, tipo, color)
                break
            if "--vision_hibrida" in arco:
                motivo = next((linea for linea in out.splitlines() if " OMITIDO:" in linea), "")
                if motivo:
                    say("   simulación del arco:", motivo)
        else: return False
        actualizar_ocupacion(ocupacion, src, pasos[k][1], tipo)
    return True


def mover(pasos, logs=None, ocupacion=None, *, desde=0, elegir_otra=False, posiciones=None):
    """-> (ok, detalle). campana termina con codigo 0 aunque OMITA un movimiento inalcanzable: solo vale si dice 'hecho'."""
    ciclo = TURNO.pop("plan_magnetico", None)
    seleccion = TURNO.pop("seleccion_hibrida", None)
    TURNO["aparcado_magnetico"] = False
    if ciclo is not None:
        from ciclo_magnetico import ejecutar
        src, dst, _, _ = pasos[0]
        modelo = TURNO.get("modelo_magnetico") if src == "d5" else None
        say(f"   brazo: {src} → {dst} (imantado, {'SmolVLA' if modelo else 'centro calibrado'})")
        try:
            resultados = ejecutar(ciclo, modelo_caliente=modelo, usar_vision=modelo is not None)
        except (OSError, RuntimeError, ValueError) as exc:
            return False, str(exc)
        TURNO["aparcado_magnetico"] = True
        say("   MEDICIONES", json.dumps(resultados, ensure_ascii=False))
        return True, ""
    ocupacion = dict(ocupacion or {})
    for src, dst, tipo, _ in pasos[:desde]:
        actualizar_ocupacion(ocupacion, src, dst, tipo)
    for k, (src, dst, tipo, color) in enumerate(pasos[desde:], start=desde):
        arco = args_arco(src, dst, tipo, color, ocupacion, paso_unico=len(pasos) == 1)
        if seleccion and (src, dst) == seleccion[:2] and "--vision_hibrida" in arco:
            arco += ["--seleccion_arco", seleccion[2]]
        # El tablero imantado necesita la vista fija despejada antes de cada origen.
        queda_en_play = not TURNO.get("fondo_imantado") and k < len(pasos) - 1
        opciones = {"elegir_otra": True} if elegir_otra and k == 0 else {}
        ok, det = _mover_paso(k, src, dst, tipo, color, logs, hay_otro=queda_en_play, arco=arco, **opciones)
        if not ok:
            return False, det
        if posiciones is not None and "--soltar_en_park" in arco:
            antes, despues = posiciones[k:k + 2]
            try:
                if not confirmar_captura(antes, despues):
                    say(f"   {src} sigue ocupada. Reintento una vez desde PARK con nuevas imágenes.")
                    avisar_y_esperar((), {}, segundos=2)
                    ok, det = _mover_paso(k, src, dst, tipo, color, logs, hay_otro=queda_en_play, arco=arco, **opciones)
                    if not ok:
                        return False, det
                    if not confirmar_captura(antes, despues):
                        return False, (f"paso {k + 1} ({src}): la pieza capturada sigue en su casilla. "
                                       "Brazo en PARK. Retira esa pieza a mano y recupera la misma jugada.")
            except (OSError, RuntimeError) as exc:
                return False, f"paso {k + 1} ({src}): no pude confirmar la retirada: {exc}"
            say(f"   Captura confirmada en cámara fija. {src} quedó libre.")
        actualizar_ocupacion(ocupacion, src, dst, tipo)
    return True, ""


def confirmar_captura(antes, despues):
    from servo_hibrido import foto

    indice, _ = confirmar_posiciones(
        (despues, antes), lambda: foto("fixed"), ocupa_para_confirmar, timeout_s=4.,
    )
    return indice == 0


def _mover_paso(k, src, dst, tipo, color, logs, hay_otro=False, arco=(), elegir_otra=False):
        say(f"   brazo: {src} -> {dst} ({tipo})")
        args = ["control/campana.py", src, dst, "--pieza", tipo, "--rapido", "--negras", "--vecinos", "--color_pieza", "N" if color == chess.BLACK else "B", "--mejorado", *extras(), *(["--queda_en_play"] if TURNO["play"] and hay_otro else []), *(["--sin_park"] if k else [])]       # 2o paso (captura): directo desde el descarte, sin pasar por park
        if TURNO.get("calibrado"):                      # modo opcional (--calibrado): cinematica calibrada de src/calibrado
            args = ["control/mover_calibrado.py", *args[1:], "--estado_juego", str(EST)]
        desde = REV.tam_log(); rc, out = run([*args, *arco])
        if rc == 6: rc, out = run([*args, *arco])                                      # la configuracion guardada ya no valia: se repite la busqueda
        while rc == PLAN_NO_DISPONIBLE:
            if elegir_otra:
                return False, "PLAN NO DISPONIBLE"
            for linea in out.splitlines():
                if linea.startswith("PLAN NO DISPONIBLE:"):
                    say("      " + linea)
            say(f"   {src} → {dst} sigue pendiente. Brazo en PARK.")
            opcion = ask("   [Enter] reintentar | [m] mover a mano | [q] salir: ", ("", "m", "q"))
            if opcion == "q":
                raise KeyboardInterrupt
            if opcion == "m":
                if completar_paso_en_park(src, dst, color):
                    return True, ""
                continue
            avisar_y_esperar((), {}, segundos=2)
            rc, out = run([*args, *arco])
        if logs is not None and "OMITIDO" not in out: logs.append(REV.leer_log(desde))
        for linea in out.splitlines():
            if linea.startswith("FASE "):
                say("      " + linea)
        fin = [l for l in out.splitlines() if l.startswith("[")]
        say("      " + (fin[-1] if fin else out.splitlines()[-1][:200]))
        if rc != 0 or f"[{src}->{dst}] hecho" not in out: return False, f"paso {k + 1} ({src}->{dst}): " + (fin[-1] if fin else out.splitlines()[-1][:200])
        return True, ""


def completar_paso_en_park(src, dst, color):
    """Confirma el mismo paso cuando el robot devolvió el control con la pinza vacía."""
    from servo_hibrido import foto

    try:
        esperado = ocupa_para_confirmar(foto("fixed")[0])
    except (OSError, RuntimeError) as exc:
        say(f"   No pude confirmar la posición actual: {exc}")
        return False
    pieza = "B" if color == chess.WHITE else "N"
    if esperado.get(src) != pieza or esperado.get(dst) is not None:
        say(f"   La foto del tablero no confirma {src} → {dst}. Revisa las piezas antes de reintentar.")
        return False
    esperado[src] = None
    if dst in esperado:
        esperado[dst] = pieza
    say(f"   Completa {src} → {dst} y retira las manos. El brazo está en PARK.")
    while True:
        if ask("   [Enter] verificar el tablero | [q] salir: ", ("", "q")) == "q":
            raise KeyboardInterrupt
        try:
            confirmar_tablero(esperado, lambda: foto("fixed"), ocupa_para_confirmar)
        except (OSError, RuntimeError) as exc:
            say(f"   {exc}")
        else:
            say("   Paso manual confirmado.")
            return True


def main():
    global LOG, HE, UMBRAL, EST
    ap = argparse.ArgumentParser()
    ap.add_argument("--arco_continuo", action="store_true", help="traslado de seis pasos para piezas con centrado calibrado")
    ap.add_argument("--vision_hibrida", nargs="?", type=Path,
                    const=ROOT / "reports/vision_hibrida/montaje_a",
                    help="referencia de cámara fija; con --centrar_casilla usa los modelos IBVS locales disponibles en esa carpeta")
    ap.add_argument("--calibrado", action="store_true", help="mueve las piezas con la cinematica calibrada y la camara de muneca (src/calibrado); si no puede planear, usa el movimiento original")
    ap.add_argument("--vision_red", action="store_true", help="lee el tablero con la red por casilla de la camara fija (src/vision_red); no hace falta vaciar el tablero")
    ap.add_argument("--yolo_sombra", action="store_true",
                    help="guardar fotogramas estables para comparar YOLO tras la partida (requiere --auto)")
    ap.add_argument("--vision_temporal", action="store_true",
                    help="acepta lecturas únicas por ocupación y pide ayuda si hay discrepancias (requiere --auto)")
    ap.add_argument("--peones", action="store_true"); ap.add_argument("--continuar", action="store_true"); ap.add_argument("--sin_robot", action="store_true"); ap.add_argument("--sin_vaciar", action="store_true", help="no recalibrar el tablero vacio: usar la referencia guardada (solo si no cambio la luz ni se movio la camara)")
    ap.add_argument("--nivel", type=int, default=5, help="nivel de Stockfish 0-20"); ap.add_argument("--comentarios", action="store_true", help="pedir un comentario tras cada jugada del robot (por defecto NO se pide nada)"); ap.add_argument("--sin_play", action="store_true", help="no usar las rutas park <-> play (comportamiento anterior)"); ap.add_argument("--centrado_rapido", action="store_true", help="centrado con la camara de muneca mas rapido"); ap.add_argument("--turno_rapido", action="store_true", help="comprobar el alcance DURANTE la cuenta atras y no re-aparcar si ya esta aparcado (sin esta opcion, como siempre)"); ap.add_argument("--revisar", action="store_true", help="tras cada jugada del robot: medir agarre, posicion final y vecinas (sin preguntar nada)"); ap.add_argument("--auto", action="store_true", help="partida SIN teclado: la camara detecta tus jugadas y el robot mueve solo (aun con avisos de riesgo). Solo pide teclado si el robot para con error")
    ap.add_argument("--inicial_confirmada", action="store_true", help="el operador confirma todas las piezas en posicion inicial; omite la comparacion inicial con fondo antiguo, conserva vision temporal")
    ap.add_argument("--centrar_casilla", action="store_true", help="Tablero imantado: objetivo XY geometrico de casilla sin detectar centro de pieza")
    ap.add_argument("--sin_centrado", action="store_true", help="usa los centros del tablero calibrado y omite el IBVS de muñeca")
    ap.add_argument("--ibvs_ficha", action="store_true", help="Usa la base de la ficha como referencia del IBVS")
    ap.add_argument("--supervisado", action="store_true", help="detecta tu jugada y pide confirmación antes de mover el robot")
    ap.add_argument("--recalibrar_tablero", action="store_true", help="actualiza la cámara fija con el tablero imantado vacío antes de iniciar")
    ap.add_argument("--ibvs_general", type=Path, help="archivo de calibración de retícula (por defecto se toma de la referencia del tablero)")
    ap.add_argument("--estado", type=Path, help="archivo de estado de esta partida, compartido con el visor")
    ap.add_argument("--modo_visor", action="store_true", help="configuración y órdenes desde el visor Cherry_Bot")
    opcion_gestos = ap.add_mutually_exclusive_group()
    opcion_gestos.add_argument("--gestos", action="store_true", help="habilita los gestos físicos previamente probados contra Cherry_Bot")
    opcion_gestos.add_argument("--sin_gestos", action="store_false", dest="gestos", help="mantiene desactivados los gestos físicos")
    ap.set_defaults(gestos=False)
    a = ap.parse_args()
    if a.modo_visor and not a.auto:
        ap.error("--modo_visor requiere --auto; también puedes usar jugar.sh")
    if a.estado is not None:
        EST = a.estado.resolve()
        if not EST.parent.is_dir() or (a.continuar and not EST.is_file()):
            ap.error(f"archivo de estado no disponible: {EST}")
    if a.centrar_casilla:
        a.arco_continuo = True
    TURNO["centrar_casilla"] = a.centrar_casilla
    TURNO["calibrado"] = a.calibrado
    if a.calibrado:
        os.environ.setdefault("SO101_CAJA", "1")         # las piezas comidas van a la cajita de home (SO101_CAJA=0 para no)
    TURNO["vision_red"] = a.vision_red
    if a.vision_red and (a.vision_hibrida or a.vision_temporal):
        ap.error("--vision_red no se combina con --vision_hibrida ni --vision_temporal")
    if a.vision_temporal and not a.auto:
        ap.error("--vision_temporal requiere --auto")
    if a.yolo_sombra and not a.auto:
        ap.error("--yolo_sombra requiere --auto")
    if a.vision_hibrida:
        a.vision_hibrida = a.vision_hibrida.resolve()
        if a.sin_play or not all((a.vision_hibrida / f).is_file() for f in ("calibracion_fija.json", "tablero_vacio.png")):
            ap.error("--vision_hibrida necesita la ruta desde PARK y la referencia fija calibrada")
    TURNO["fondo_imantado"] = bool(a.centrar_casilla and a.vision_hibrida)
    if a.ibvs_ficha and (not TURNO["fondo_imantado"] or a.sin_centrado):
        ap.error("--ibvs_ficha requiere tablero imantado y centrado de muñeca")
    TURNO["ibvs_ficha"] = a.ibvs_ficha
    if a.sin_centrado and (not TURNO["fondo_imantado"] or a.ibvs_general):
        ap.error("--sin_centrado requiere --centrar_casilla y --vision_hibrida sin --ibvs_general")
    TURNO["sin_centrado"] = a.sin_centrado
    if a.ibvs_general and not TURNO["fondo_imantado"]:
        ap.error("--ibvs_general requiere tablero imantado")
    TURNO["ibvs_general"] = None
    if TURNO["fondo_imantado"] and not a.sin_centrado:
        modelo_reticula = a.ibvs_general or a.vision_hibrida / "ibvs_reticula.json"
        if not modelo_reticula.is_file():
            ap.error(f"falta la calibración de retícula de muñeca: {modelo_reticula}")
        TURNO["ibvs_general"] = modelo_reticula.resolve()
    if a.recalibrar_tablero and (not TURNO["fondo_imantado"] or a.continuar):
        ap.error("--recalibrar_tablero requiere una partida nueva con --centrar_casilla y --vision_hibrida")
    if TURNO["fondo_imantado"]:
        import ocupacion as O
        HE = a.vision_hibrida
        try:
            O.usar_referencia(HE)
        except ValueError as exc:
            ap.error(str(exc))
        UMBRAL = O.UMBRAL
    if a.revisar and not a.auto: raise SystemExit("--revisar se usa junto con --auto")
    carpeta = GAMES / time.strftime("%Y%m%d_%H%M%S"); carpeta.mkdir(parents=True); LOG = open(carpeta / "registro.txt", "a")
    obs_f = open(carpeta / "observaciones.csv", "a", newline=""); obs_w = csv.writer(obs_f); obs_w.writerow(["turno", "jugada", "movimientos", "resultado", "duracion_s", "temp_hombro", "observacion"])
    say(f"PARTIDA AUTOMATICA | registro en {carpeta}")
    if not Path("/usr/games/stockfish").exists(): raise SystemExit("falta Stockfish en /usr/games/stockfish")
    if not a.sin_robot:
        T = temperaturas()
        if any(v is None for v in T.values()): raise SystemExit(f"el robot no responde ({T}): revisa USB y alimentacion")
        say("robot conectado | temperaturas", T)
    srv = servidor(); eng = None; canal = None; st = {}
    recursos = ExitStack()
    try:
        magnetico = a.turno_rapido and a.centrado_rapido and not a.sin_play and not a.sin_robot and not a.vision_hibrida and not a.arco_continuo and not a.calibrado   # --calibrado: siempre Slotine-Li
        TURNO["vision_hibrida"] = a.vision_hibrida
        TURNO["quieto_jugada"] = .2 if a.vision_hibrida else (1.5 if a.turno_rapido and a.centrado_rapido else 2.5)
        modelo_magnetico = None
        if magnetico:
            from ciclo_magnetico import CentradoSmolVLA
            try:
                modelo_magnetico = recursos.enter_context(CentradoSmolVLA())
            except (OSError, RuntimeError, ValueError) as exc:
                say(f"   SmolVLA no disponible; se usará el centro calibrado. {exc}")
        if a.continuar:
            st = json.loads(EST.read_text()); say("continuo la partida guardada:", " ".join(st["jugadas"]) or "(sin jugadas)")
        else:
            st = dict(fen=FEN_PEONES if a.peones else chess.STARTING_FEN, descarte=0, jugadas=[], peones=a.peones)
            st["fen_inicial"] = st["fen"]
        st.setdefault("carpetas", []).append(carpeta.name)
        if not a.continuar:                      # que el visor muestre la partida nueva ya, no la anterior mientras se colocan piezas
            if EST.is_file():
                EST.with_name("partida_estado_anterior.json").write_text(EST.read_text())
            guardar_estado_estricto(st, EST)
        virt = VIRTUALES if st.get("peones") else ()
        b = chess.Board(st.get("fen_inicial", FEN_PEONES if virt else chess.STARTING_FEN))
        for san_guardado in st["jugadas"]:
            b.push_san(san_guardado)
        if b.fen() != st["fen"]:
            b = chess.Board(st["fen"])
        if st.get("modo_partida") == "dos" and not a.modo_visor:
            raise RuntimeError("Esta partida de dos personas necesita --modo_visor")
        if a.modo_visor:
            canal = CanalPartida(st, lambda: guardar_estado_estricto(st, EST), carpeta)
            if not a.continuar:
                canal.fase("configurando")
                config = canal.esperar("config")
                st.update(modo_partida=config["modo"], nombre=config["nombre"], nombre2=config["nombre2"], elo=config["elo"])
                escribir_json(CONFIG, dict(modo=st["modo_partida"], nombre=st["nombre"], nombre2=st["nombre2"],
                                           elo=st["elo"], control="opt", ts=time.time()))
            if st.get("resultado"):
                return esperar_nueva(canal)
            canal.fase("instalando", aviso="Recuperando la partida." if a.continuar else "Coloca las piezas en la posición inicial cuando se despeje el tablero.")
        else:
            st.pop("visor", None)
        dos_personas = st.get("modo_partida") == "dos"
        con_gestos = a.gestos and not a.sin_robot and not dos_personas
        if not a.sin_robot:
            pendiente_gesto = leer_json(ROOT / "reports/gesto_reposo_pendiente.json")
            if pendiente_gesto.get("estado") == "reposo_pendiente":
                ejecutar_gesto("reposo", canal, st)
            elif pendiente_gesto:
                return mantener_aviso_gesto(canal, "Hay un gesto interrumpido. Recupera PARK y confirma reposo antes de mover piezas.")
        st.pop("aviso_gesto", None)
        excluidas, aviso_operador = set(), ""
        pasos_hechos = 0
        if a.continuar and TURNO["fondo_imantado"] and not a.sin_robot:
            pasos_guardados = []
            if st.get("robot_pendiente") and st.get("robot_pendiente_fen", b.fen()) == b.fen():
                jugada_guardada = b.parse_uci(st["robot_pendiente"])
                if canal or not jugada_guardada.promotion:
                    pasos_guardados = plan_jugada(b, jugada_guardada, st["descarte"])
            pasos_hechos = recuperar_turno(b, virt, pasos_guardados)
        if not a.continuar:
            if not a.sin_robot:
                say("aparcando el brazo para que no tape el tablero...")
                rc, out = aparcar(soltar=not TURNO["fondo_imantado"])
                if rc:
                    raise RuntimeError(out.splitlines()[-1])
            if TURNO["fondo_imantado"]:
                say("Cámara fija con retícula y fondo del tablero imantado:", HE)
                if a.recalibrar_tablero:
                    from tablero_imantado import recalibrar
                    from so101_kin import load_config
                    say("1) Deja el tablero vacío con las cuatro esquinas visibles y retira las manos.")
                    cfg = load_config()
                    repetir = una_vez()
                    while True:
                        try:
                            error = recalibrar(HE, cfg)
                        except (RuntimeError, OSError, cv2.error) as exc:
                            repetir(str(exc))
                            time.sleep(.6)
                            continue
                        say(f"   Cámara fija calibrada ({error:.2f} px RMS).")
                        break
            elif not a.sin_vaciar and not a.vision_red:
                calibrar_vacio(carpeta, a.auto)
            if con_gestos:
                ejecutar_gesto("saludo", canal, st)
            if canal:
                canal.fase("instalando", aviso="Coloca las piezas en la posición inicial y retira las manos.")
            calibrar_colores(b, carpeta, virt, a.auto, inicial_confirmada=a.inicial_confirmada and not canal)
            if canal:
                from servo_hibrido import foto

                while True:
                    try:
                        confirmar_tablero(esperada(b, virt), lambda: foto("fixed"), ocupa_para_confirmar)
                        break
                    except RuntimeError as exc:
                        say(f"   {exc}. Acomoda las 32 piezas y retira las manos.")
        guardar_estado_estricto(st, EST)
        if not dos_personas:
            eng = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")
            eng.configure({"Skill Level": a.nivel})
        say("\nJUEGAS CON BLANCAS. Mano en la alimentacion cuando el robot se mueva. 'q' para salir en cualquier pregunta.")
        ignorar = set(); visto = None
        auditoria = None
        if a.yolo_sombra:
            destino = carpeta / "yolo_sombra"
            try:
                destino.mkdir()
                shutil.copyfile(HE / "lattice_fija_px.npy", destino / "lattice_fija_px.npy")
                auditoria = destino
                say(f"   auditoría YOLO: {auditoria}")
            except OSError as exc:
                say(f"   auditoría YOLO no disponible: {exc}")
        referencia_turno = confirmar_coronacion(canal, st) if canal and st.get("coronacion_pendiente") else None
        if a.auto:
            if a.vision_temporal and b.turn == chess.WHITE and referencia_turno is None:
                _, _, referencia_turno = vigilar(virt, lambda o, q, img: True if q >= 0.4 else None, solo_movimiento=True)
                say("   visión temporal: referencia guardada (sin verificación de tablero). Mueve y retira la mano.")
            else:
                say("MODO AUTOMATICO: no hace falta teclado. Mueve y retira la mano. Ctrl+C para salir.")
        while not b.is_game_over():
            say("\n" + str(b) + "\n")
            if b.turn == chess.WHITE and a.auto:
                if canal:
                    canal.fase("turno_humano")
                say("TU TURNO: mueve y retira la mano del tablero.")
                m = esperar_jugada(b, virt, ignorar, auditoria, referencia_turno,
                                   antes_de_leer=canal.leer if canal else None)
                if a.vision_temporal and not m:
                    if canal:
                        canal.fase("turno_humano", aviso="Acomoda las piezas y retira las manos para que pueda leer la jugada.")
                        _, _, referencia_turno = vigilar(virt, lambda o, q, img: True if o == esperada(b, virt) and q >= .4 else None,
                                                         antes_de_leer=canal.leer)
                        continue
                    entrada = ask("   lectura ambigua. [Enter] releer | [q] salir | SAN/UCI para confirmar: ")
                    if entrada.lower() == "q":
                        break
                    if entrada.lower() == "r" or not entrada:
                        continue
                    if entrada:
                        try:
                            m = b.parse_san(entrada)
                        except ValueError:
                            say("   jugada no legal")
                            continue
                if canal and m.promotion:
                    canal.fase("corona_humana", promocion=dict(tipo="elegir", hasta=chess.square_name(m.to_square)))
                    pieza = canal.esperar("corona").get("pieza")
                    m = b.parse_uci(m.uci()[:4] + pieza)
                if canal:
                    canal.fase("pensando")
                capturo_dama = b.piece_type_at(m.to_square) == chess.QUEEN
                say(f"\a   humano: {b.san(m)}"); st["jugadas"].append(b.san(m)); b.push(m); st["fen"] = b.fen()
                guardar_estado_estricto(st, EST)
                if con_gestos and capturo_dama and not b.is_game_over():
                    avisar_y_esperar(virt, esperada(b, virt), segundos=2)
                    ejecutar_gesto("le_comen_dama", canal, st)
                continue
            if b.turn == chess.WHITE:
                r = ask("TU TURNO: mueve, retira la mano y pulsa Enter (o escribe tu jugada, p.ej. e4; q = salir): ")
                if r.lower() == "q": break
                if r:
                    try: m = b.parse_san(r)
                    except ValueError: say("   jugada no legal"); continue
                else:
                    m, mot = inferir(b, leer(virt), virt)
                    if m is None: say("   no reconozco tu jugada:", mot, "\n   centra las piezas y repite, o escribela a mano."); continue
                    if ask(f"   he leido {b.san(m)}. ¿correcto? [Enter = si / n = no]: ", ("", "n", "q")) != "": continue
                say(f"   humano: {b.san(m)}"); st["jugadas"].append(b.san(m)); b.push(m); st["fen"] = b.fen(); EST.write_text(json.dumps(st, indent=1))
                continue
            raiz = None
            if st.get("peones"):
                raiz = [m for m in b.legal_moves if b.piece_at(m.from_square).piece_type == chess.PAWN and not m.promotion and not b.is_en_passant(m)]
                if not raiz: say("el robot no tiene movimientos de peon: fin"); break
            if not dos_personas:
                aplicar_elo(eng)
            TURNO.update(control=leer_control(), rapido=a.turno_rapido, centrado_rapido=a.centrado_rapido,
                         vision_hibrida=a.vision_hibrida,
                         play=not a.sin_play, arco=a.arco_continuo, magnetico=magnetico,
                         modelo_magnetico=modelo_magnetico, plan_magnetico=None)
            if a.sin_centrado:
                control_jugada = "centros calibrados del tablero"
            elif TURNO["fondo_imantado"]:
                control_jugada = "centro calibrado + IBVS de ficha" if a.ibvs_ficha else "centro calibrado + IBVS de retícula"
            elif a.vision_hibrida:
                control_jugada = "6 pasos + fija/IBVS"
            else:
                control_jugada = "6 pasos" if a.arco_continuo else CONTROLES[TURNO["control"]]
            say("Control de esta jugada: " + control_jugada + (" | turno rapido" if a.turno_rapido else ""))
            ocupacion = {chess.square_name(q): P.NOMBRE[p.piece_type] for q, p in b.piece_map().items() if chess.square_name(q) not in virt}
            t_turno = time.perf_counter()
            if dos_personas:
                m = elegir_jugada_pantalla(b, st, canal, excluidas, raiz=raiz, aviso=aviso_operador)
            else:
                m = elegir_primera_jugada(eng, b, st, EST, rapido=a.turno_rapido, raiz=raiz)
            san = b.san(m)
            pasos = plan_jugada(b, m, st["descarte"])
            desde, pasos_hechos = pasos_hechos, 0
            pendientes = pasos[desde:]
            if dos_personas and not a.sin_robot and not desde and TURNO["fondo_imantado"]:
                canal.fase("pensando", aviso="Preparando la jugada…")
                if not comprobar_alcance_operador(pasos, ocupacion):
                    excluidas.add(m.uci())
                    aviso_operador = "El brazo no puede hacer esa jugada. Elige otra."
                    st.pop("robot_pendiente", None)
                    st.pop("robot_pendiente_fen", None)
                    guardar_estado_estricto(st, EST)
                    continue
            if canal:
                canal.fase("moviendo", aviso="Manos fuera del tablero.")
            descarte = max([min(st["descarte"], 14)] +
                           [int(d.split(":")[2]) + 1 for _, d, _, _ in pasos if d.startswith("D:L:")])
            if pendientes:
                say(f"ROBOT juega {san}: " + ", ".join(f"{s}->{d} ({t})" for s, d, t, _ in pendientes))
            if m.promotion:
                tipo_promocion = {chess.QUEEN: "dama", chess.ROOK: "torre",
                                  chess.BISHOP: "alfil", chess.KNIGHT: "caballo"}[m.promotion]
                say(f"   Promoción a {tipo_promocion} en {chess.square_name(m.to_square)}.")
            if not pendientes:
                modo = ""
            elif not a.sin_robot:
                if a.supervisado and not canal:
                    modo = ask("   [Enter] ejecutar con el robot | [m] hacer esta jugada a mano | [q] salir: ", ("", "m", "q"))
                    if modo == "" and a.auto:
                        avisar_y_esperar(virt, esperada(b, virt), ignorar, 2 if a.turno_rapido else 6)
                elif a.auto:
                    modo = ""
                    avisar_y_esperar(virt, esperada(b, virt), ignorar, 1 if a.calibrado else 2 if a.turno_rapido else 6)
                else: modo = ask("   [Enter] mover robot | [m] lo muevo yo a mano | [q] salir: ", ("", "m", "q"))
            else: modo = "m"
            if modo == "q": break
            t0 = time.time(); resultado = "manual"; detalle = ""; rev = None; logs = []
            say(f"TIEMPO preparar y avisar: {time.perf_counter() - t_turno:.1f} s")
            antes = frame(6) if a.revisar and modo == "" else None; ocupadas = [chess.square_name(q) for q in b.piece_map() if chess.square_name(q) not in virt]
            if modo == "" and pendientes:
                while (hombro := temperatura_hombro_confirmada()) is not None:
                    say(f"   Hombro a {hombro} °C en lecturas consecutivas. Vuelvo a medir en 5 s.")
                    time.sleep(5)
                t_mov = time.perf_counter()
                posiciones = posiciones_del_turno(b, virt, pasos) if TURNO["fondo_imantado"] else None
                ok, detalle = mover(pasos, logs, ocupacion, desde=desde, elegir_otra=dos_personas, posiciones=posiciones)
                resultado = "robot ok" if ok else "FALLO"
                say(f"TIEMPO mover ({len(pendientes)} paso/s): {time.perf_counter() - t_mov:.1f} s")
                if ok:
                    if not (TURNO.get("aparcado_magnetico") or a.calibrado or ((a.arco_continuo or a.vision_hibrida) and TURNO["play"])): aparcar()   # --calibrado ya deja el brazo en PARK
                else:
                    if dos_personas and detalle == "PLAN NO DISPONIBLE":
                        excluidas.add(m.uci())
                        aviso_operador = "El brazo no puede hacer esa jugada. Elige otra."
                        st.pop("robot_pendiente", None)
                        st.pop("robot_pendiente_fen", None)
                        guardar_estado_estricto(st, EST)
                        continue
                    say("\n   Movimiento pendiente.", detalle)
                    say("    Si hay una pieza sujeta, asegúrala antes de aparcar y despeja el recorrido.")
                    if a.auto and TURNO["fondo_imantado"]:
                        say("   La partida sigue abierta. Para llevar el brazo a PARK con el recorrido despejado, usa ./py.sh control/ruta.py park --go --suave --mantener-par")
                        if ask("   [Enter] recuperar la jugada desde PARK | [q] salir: ", ("", "q")) == "q":
                            break
                        pasos_hechos = recuperar_turno(b, virt, pasos)
                        if dos_personas and not pasos_hechos:
                            excluidas.add(m.uci())
                            aviso_operador = "Elige otra jugada desde esta posición."
                            st.pop("robot_pendiente", None)
                            st.pop("robot_pendiente_fen", None)
                            guardar_estado_estricto(st, EST)
                        continue
                    if a.auto:
                        say("\a    No muevo el brazo. Para aparcarlo (con el area despejada y la mano en la alimentacion):  ./py.sh control/ruta.py park --go\n    Despues sigue la partida con:  ./jugar.sh --continuar"); break
                    if ask("    ¿abro el gripper? [Enter = si / n = no]: ", ("", "n")) == "": abrir_gripper()
                    if ask("    ¿aparco el brazo? (se mueve) [Enter = si / n = no, apago yo la alimentacion]: ", ("", "n")) == "":
                        rc, out = aparcar(); say("   aparcado" if rc == 0 else "   go_park fallo: " + out[-200:])
            if antes is not None:                                              # revision ANTES de que se corrija nada a mano
                try:
                    time.sleep(1.5)
                    despues = frame(6)
                    k_ = len(st["jugadas"]) + 1; base_ = carpeta / f"{k_:02d}_rev"
                    cv2.imwrite(f"{base_}_antes.png", antes); cv2.imwrite(f"{base_}_despues.png", despues)
                    hov = ROOT / "reports/centrado/ultima_hover.jpg"
                    if hov.exists() and hov.stat().st_mtime > t0: shutil.copy(hov, f"{base_}_muneca.jpg")
                    rev, lineas = REV.revisar(antes, despues, [(q, d, t, c == chess.BLACK) for q, d, t, c in pasos], logs, ocupadas)
                    say("   REVISION de la jugada " + san + ":"); [say("     " + x) for x in lineas]
                except Exception as ex: say(f"   (revision no disponible: {ex})"); rev = dict(pasos=[], error=str(ex))
                rev.update(control=TURNO["control"], turno_rapido=TURNO["rapido"], turno=len(st["jugadas"]) + 1, jugada=san, resultado=resultado, detalle=detalle, duracion_s=round(time.time() - t0))
            if resultado == "FALLO" and a.auto:
                if rev is not None:
                    with open(carpeta / "revision.jsonl", "a") as fr: fr.write(json.dumps(rev, ensure_ascii=False) + "\n")
                obs_w.writerow([len(st["jugadas"]) + 1, san, " ".join(f"{q}->{d}" for q, d, _, _ in pasos), resultado + " " + detalle, round(time.time() - t0), None, ""]); obs_f.flush()
                say(f"\a   El robot no completo {san}."); break
            if modo == "m" and a.auto and not a.supervisado:
                say(f"\a   HAZ TU la jugada del robot ({san}: " + ", ".join(f"{q}->{d}" for q, d, _, _ in pendientes) + ").")
            elif modo == "m" or resultado == "FALLO":
                ask(f"   haz a mano la jugada del robot ({san}: " + ", ".join(f"{s}->{d}" for s, d, _, _ in pendientes) + ") y pulsa Enter... ")
            if not (a.turno_rapido and a.centrado_rapido):
                time.sleep(1.5)
            k = len(st["jugadas"]) + 1
            if canal:
                canal.fase("verificando")
            if modo == "" or (modo == "m" and (a.supervisado or canal)):
                from servo_hibrido import foto as foto_confirmacion
                esperado_final = b.copy()
                esperado_final.push(m)
                # tambien vale que ya hayas respondido: la posicion tras la jugada del robot mas una legal tuya
                validas = [esperada(esperado_final, virt)]
                for r_ in esperado_final.legal_moves:
                    tras = esperado_final.copy(); tras.push(r_)
                    validas.append(esperada(tras, virt))
                while True:
                    try:
                        cual, img = confirmar_posiciones(validas, lambda: foto_confirmacion("fixed"), ocupa_para_confirmar)
                        if cual:
                            say("   ya habias respondido: la tomo como tu jugada")
                        break
                    except RuntimeError as exc:
                        say(f"   {exc}. Espero una nueva lectura de {san}.")
                cv2.imwrite(str(carpeta / f"{k:02d}_tablero_confirmado.jpg"),img)
                say("   tablero final confirmado en tres imagenes nuevas")
            else:
                img = frame(1 if a.turno_rapido and a.centrado_rapido else 4)
            cv2.imwrite(str(carpeta / f"{k:02d}_{san.replace('+', '').replace('#', '')}.jpg"), cv2.resize(img, (960, 540)))
            if a.auto and a.vision_temporal:
                referencia_turno = img
            capturo_dama = b.piece_type_at(m.to_square) == chess.QUEEN
            b.push(m); st.update(fen=b.fen(), descarte=descarte); st.pop("robot_pendiente", None); st.pop("robot_pendiente_fen", None); st["jugadas"].append(san)
            if m.promotion and not canal:                # sin repuestos para el robot: mueve el peon y el cambio lo haces tu
                say(f"\a   CORONACION: cambia el peón negro de {chess.square_name(m.to_square)} por "
                    f"{ {chess.QUEEN: 'una dama', chess.ROOK: 'una torre', chess.BISHOP: 'un alfil', chess.KNIGHT: 'un caballo'}[m.promotion]} negra"
                    .replace("un alfil negra", "un alfil negro").replace("un caballo negra", "un caballo negro"))
            if canal and m.promotion:
                st["coronacion_pendiente"] = dict(tipo="cambiar", pieza=chess.piece_symbol(m.promotion), hasta=chess.square_name(m.to_square))
            guardar_estado_estricto(st, EST)
            if canal and m.promotion:
                referencia_turno = confirmar_coronacion(canal, st)
            if con_gestos and modo == "" and capturo_dama and not b.is_game_over():
                avisar_y_esperar(virt, esperada(b, virt), segundos=2)
                ejecutar_gesto("come_dama", canal, st)
                if a.vision_temporal:
                    referencia_turno = frame(1)
            excluidas.clear()
            aviso_operador = ""
            if a.auto:
                nota = ""
                if rev is not None:
                    if a.comentarios: nota = input("\a   TU COMENTARIO de esta jugada (Enter = todo bien): ").strip()
                    rev["comentario"] = nota
                    if LOG and a.comentarios: LOG.write(time.strftime("%H:%M:%S ") + "comentario: " + nota + "\n"); LOG.flush()
                    with open(carpeta / "revision.jsonl", "a") as fr: fr.write(json.dumps(rev, ensure_ascii=False) + "\n")
                obs_w.writerow([k, san, " ".join(f"{q}->{d}" for q, d, _, _ in pasos), resultado + (" " + detalle if detalle else ""), round(time.time() - t0), None if a.sin_robot else temperaturas().get("shoulder_lift"), nota]); obs_f.flush()
                continue
            nota = ask("   OBSERVACION de esta jugada (Enter = todo bien): ")
            obs_w.writerow([k, san, " ".join(f"{s}->{d}" for s, d, _, _ in pasos), resultado + (" " + detalle if detalle else ""), round(time.time() - t0),
                            None if a.sin_robot else temperaturas().get("shoulder_lift"), nota]); obs_f.flush()
        if b.is_game_over():
            guardar_final(b, st, carpeta, b.result(), motivo_fin(b))
            if con_gestos and b.is_checkmate():
                avisar_y_esperar(virt, esperada(b, virt), segundos=2)
                ejecutar_gesto("gana" if b.result() == "0-1" else "pierde", canal, st)
            if canal:
                return esperar_nueva(canal)
    except OrdenPartida as exc:
        orden = exc.orden
        if orden["orden"] == "nueva":
            if not st.get("resultado"):
                guardar_final(b, st, carpeta, "*", "partida cerrada al empezar otra")
            return REINICIAR
        bando = orden["bando"]
        nombre = st.get("nombre", "Jugador") if bando == "w" else st.get("nombre2", "Jugador 2")
        guardar_final(b, st, carpeta, "0-1" if bando == "w" else "1-0", f"{nombre} se rinde")
        if con_gestos and bando == "w":
            avisar_y_esperar(virt, esperada(b, virt), segundos=2)
            try:
                ejecutar_gesto("gana", canal, st)
            except RuntimeError as exc:
                return mantener_aviso_gesto(canal, str(exc))
        return esperar_nueva(canal)
    except RuntimeError as exc:
        if st.get("aviso_gesto"):
            return mantener_aviso_gesto(canal, str(exc))
        say(f"\nPARADO: {exc}. La primera jugada se conserva; no se busca una alternativa.")
    except (KeyboardInterrupt, EOFError):
        say("\ninterrumpido por el usuario. Si el brazo quedo sosteniendo: ./py.sh control/go_park.py --go --release")
    finally:
        recursos.close()
        if eng:
            try: eng.quit()
            except chess.engine.EngineTerminatedError: pass
        if srv: srv.terminate()
        if a.revisar: say("\nRESUMEN DE LA REVISION:\n" + "\n".join(REV.resumen(carpeta)))
        say(f"registro y observaciones en {carpeta}\nestado guardado en {EST}; para seguir, añade --continuar al mismo comando")


if __name__ == "__main__": raise SystemExit(main())
