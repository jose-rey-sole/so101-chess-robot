#!/usr/bin/env python3
"""CAMPANA AUTOMATICA de pick&place: el peon esta en la 1a casilla y el robot lo lleva por la cadena de casillas (cada destino es el origen del siguiente), midiendo tras cada
jugada el error con la camara fija (medir_destino --apply, que ademas aprende el parche) y registrando todo en reports/campana.csv. Usted solo coloca el peon al principio.
  ./py.sh control/campana.py h1 a8 h8 a4        # peon en h1; mueve h1->a8, a8->h8, h8->a4
Para: jugada con codigo de salida != 0, simulacion con etapas a REVISAR (se omite ese destino y se informa), medida fallida o error > --max_err_mm."""
import argparse, csv, json, math, os, re, signal, subprocess, sys, tempfile, time
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parent.parent
import yaml
from confirmaciones import PLAN_NO_DISPONIBLE
TOP_MM = float(yaml.safe_load(open(ROOT.parent / 'configs/config.yaml'))['board']['top_z_m']) * 1000.0                       # altura de la cara superior del tablero (el agarre se define SOBRE el tablero, no absoluto)
CACHE = ROOT / 'reports/campana_cache.json'
# NIVEL DE VELOCIDAD del camino de partida (solo con --turno_rapido --centrado_rapido). SO101_VEL_LEGADO: 0 = como antes | 1 = moderado (por defecto) | 2 = rapido.
# Usan opciones que pick_place_real ya tiene (con sus guardas: lazo desbocado, limites articulares, holgura) y que la SIMULACION valida antes de mover: si algo queda a REVISAR no se mueve nada.
NIVEL_LEGADO = max(0, min(2, int(os.environ.get("SO101_VEL_LEGADO", "0"))))
PERFILES = {
    0: {},
    1: dict(agil=True, settle="1.0", giro="1.4", approach="1.5", tope_transporte=0.5, vel_ruta="1.8"),
    2: dict(agil=True, settle="0.6", giro="2.0", approach="2.0", tope_transporte=0.9, fast_servo="2400", fast_acc="150", vel_ruta="1.8"),
}
PERFIL = {}                 # el perfil que se aplica (se rellena en main)


def tspeed_para(c):
    """velocidad de transporte para una configuracion en cache: la guardada (nivel 0) o, en niveles rapidos, la que permite el pico simulado sin pasar del tope del nivel"""
    if not PERFIL or "pico" not in c:
        return c["tspeed"]
    return round(min(PERFIL["tope_transporte"], max(0.15, 0.3 * 2.0 / max(float(c["pico"]), 1e-3))), 2)
def seleccion_arco(datos, firma, candidatos):
    if not isinstance(datos, dict) or datos.get("firma") != firma:
        return None
    hover, tilts, velocidad = datos.get("hover"), datos.get("separate_tilts"), datos.get("transporte")
    if type(tilts) is not bool or type(velocidad) not in (int, float):
        return None
    extra = ["--separate_tilts"] if tilts else []
    if (hover, extra) not in candidatos or not 0.15 <= velocidad <= PERFIL.get("tope_transporte", 0.32):
        return None
    return hover, velocidad, extra


BASE = ["--piece", "pawn", "--extra_hover_mm", "28", "--comp_map", "--open_margin_mm", "8", "--release_margin_mm", "5", "--closing", "tangential", "--speed", "0.6", "--transport_speed", "0.15", "--via_radius_mm", "170",
        "--hz", "30", "--min_clear_grasp_mm", "2.0", "--max_rate", "0.55", "--lead_stop_deg", "14", "--settle_s", "0.4", "--use_patches", "--vs_pick", "--learn_src", "--vs_iters", "8", "--vs_max_step_mm", "8", "--vs_gain", "0.9", "--grasp_z_mm", str(round(TOP_MM + 26.0, 1)), "--joint_descent_r_mm", "1", "--allow_any_start"]

def run(args, log):
    p = subprocess.run([str(ROOT / "py.sh"), "control/pick_place_real.py", *args], cwd=ROOT, capture_output=True, text=True); out = p.stdout + "\n" + p.stderr
    log.write(f"\n$ pick_place_real {' '.join(args)}\n{out}\n"); log.flush(); return p.returncode, out


def guardar_foto_fija(carpeta):
    captura = Path(carpeta) / "preagarre.jpg"
    with urlopen("http://127.0.0.1:8766/fixed_raw.jpg", timeout=2) as respuesta:
        captura.write_bytes(respuesta.read())
    return captura

def leer_pose():
    from random_squares import Driver; from so101_kin import load_config; from mirror_raw_readonly import IDS
    d = Driver(load_config()["real_robot"]["port"])
    try:
        raw = {n: d.r2(i, 56) for n, i in IDS.items()}
    finally: d.close()
    return None if any(v is None for v in raw.values()) else raw

def buscar_paralelo(candidatos, log, n_par=16):
    """simula varias configuraciones A LA VEZ (con la pose ya leida, sin puerto serie) y devuelve la primera valida EN ORDEN DE PREFERENCIA: (indice o None, salida). Mata las que sobren antes de volver."""
    procs, res = {}, {}; sig = 0; env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    try:
        while True:
            while sig < len(candidatos) and len([k for k in procs if k not in res]) < n_par:
                f = tempfile.TemporaryFile("w+"); procs[sig] = (subprocess.Popen([str(ROOT / "py.sh"), "control/pick_place_real.py", *candidatos[sig]], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True), f); sig += 1
            for k, (p, f) in procs.items():
                if k not in res and p.poll() is not None:
                    f.seek(0); res[k] = (p.returncode, f.read()); log.write(f"\n$ pick_place_real {' '.join(candidatos[k])}\n{res[k][1]}\n"); log.flush()
            for k in range(len(candidatos)):                                          # decidir en orden
                if k not in res: break
                if res[k][0] == 0 and "SIMULACION OK" in res[k][1]: return k, res[k][1]
            else: return None, res[len(candidatos) - 1][1]
            time.sleep(0.2)
    finally:
        for k, (p, f) in procs.items():
            if p.poll() is None:
                try: os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                p.wait()
            f.close()

def ruta(destino, *, mantener_par=False):
    inicio = time.perf_counter()
    p = subprocess.run([str(ROOT / "py.sh"), "control/ruta.py", destino, "--go", *(["--mantener-par"] if mantener_par else []), *(["--suave", "--vel", "0.6"] if NIVEL_LEGADO == 0 else []), *(["--vel", PERFIL["vel_ruta"]] if PERFIL.get("vel_ruta") else [])], cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0: print(f"PARADO: no pude ir a {destino}: {(p.stdout + p.stderr).strip().splitlines()[-1][:250]}"); sys.exit(8)
    print(f"FASE ruta a {destino}: {time.perf_counter() - inicio:.2f} s", flush=True)


def main():
    global BASE
    ap = argparse.ArgumentParser(); ap.add_argument("squares", nargs="+"); ap.add_argument("--max_err_mm", type=float, default=5.0); ap.add_argument("--no_stop_err", action="store_true"); ap.add_argument("--pieza", default="pawn", choices=["pawn", "rook", "knight", "bishop", "queen", "king"], help="tipo de pieza (altura de agarre y limite de cierre propios)"); ap.add_argument("--partida", action="store_true", help="MODO PARTIDA: comprobacion previa con la camara pero sin medir ni aprender parches despues (con servo visual solo si la pieza es blanca)"); ap.add_argument("--negras", action="store_true", help="piezas NEGRAS: sin servo visual de muneca (no las ve), posicion de la camara fija por resta de fondo, verificacion del agarre por contacto del gripper"); ap.add_argument("--rapido", action="store_true", help="MODO PARTIDA: sin comprobar con la camara antes ni medir/aparcar despues (el brazo no pasa por park entre jugadas)"); ap.add_argument("--parar_antes_cerrar", action="store_true", help="diagnostico: baja al agarre y para antes de cerrar (guarda la foto de muneca)"); ap.add_argument("--z_agarre", type=float, default=None, help="altura del centro del pad SOBRE el tablero (mm); por defecto 26"); ap.add_argument("--descenso_articular", action="store_true", help="con --vecinos: mantener los descensos/ascensos por articulaciones (por defecto cartesianos)"); ap.add_argument("--precarga_mm", type=float, default=None, help="precarga de la holgura al agarrar (mm); por defecto 3 con --vecinos"); ap.add_argument("--color_pieza", choices=["N", "B"], default=None); ap.add_argument("--alinear_modo", choices=["agarre", "destino"], default=None); ap.add_argument("--vecinos", action="store_true", help="hay piezas vecinas: hover vertical puro (>= 45 mm sobre el tablero) y apertura estrecha"); ap.add_argument("--open_margin", type=float, default=None, help="margen de apertura del gripper sobre el ancho de la pieza (mm); por defecto 8; con vecinas laterales usar ~4"); ap.add_argument("--src_err", type=float, nargs=2, default=None, help="error del origen (dx dy mm) medido a mano/camara fija para la 1a jugada"); ap.add_argument("--mejorado", action="store_true", help="configuracion del 27-nov: ganancias para piezas, parches recalibrados, trayectoria optimizada, 120 Hz y asentamiento"); ap.add_argument("--sin_park", action="store_true", help="no pasar por park antes del primer movimiento (encadenar capturas: sube desde donde este y va directo)"); ap.add_argument("--turno_rapido", action="store_true", help="no re-aparcar si ya esta aparcado; guardar en cache la configuracion hallada al simular"); ap.add_argument("--sin_optimizar", action="store_true", help="controlador actual SIN trayectoria optimizada (comparacion)"); ap.add_argument("--queda_en_play", action="store_true", help="con --via_play: al terminar se queda en play (hay otro movimiento a continuacion)"); ap.add_argument("--via_play", action="store_true", help="park -> play -> jugada -> play -> park (ruta ensenada, control/ruta.py)"); ap.add_argument("--centrado_rapido", action="store_true", help="centrado mas rapido (ver pick_place_real)"); ap.add_argument("--solo_simular", action="store_true", help="solo busca una configuracion valida en simulacion: NO mueve el robot")
    ap.add_argument("--arco_continuo", action="store_true", help="traslado de seis pasos entre casillas")
    ap.add_argument("--ocupacion", type=json.loads, default={}, help="piezas vecinas por casilla en JSON (opcional)")
    ap.add_argument("--vision_hibrida", type=Path, help="referencia fija para centrar piezas con ambas cámaras")
    ap.add_argument("--seleccion_arco", type=json.loads, help=argparse.SUPPRESS)
    ap.add_argument("--medir_preagarre", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--centrar_casilla", action="store_true", help="Tablero imantado: objetivo XY geometrico de casilla sin detectar centro de pieza")
    ap.add_argument("--sin_centrado", action="store_true", help="omite el IBVS de muñeca y usa la geometría calibrada del tablero")
    ap.add_argument("--ibvs_ficha", action="store_true", help="Usa la base de la ficha como referencia del IBVS")
    ap.add_argument("--ibvs_general", type=Path, help="archivo de calibración de retícula (por defecto se toma de la referencia del tablero)")
    ap.add_argument("--soltar_en_park", action="store_true", help="lleva la captura a PARK y abre la pinza allí")
    a = ap.parse_args()
    fija_imantada = a.centrar_casilla and a.vision_hibrida is not None
    if a.ibvs_ficha and (not fija_imantada or a.sin_centrado):
        ap.error("--ibvs_ficha requiere tablero imantado y centrado de muñeca")
    if a.soltar_en_park and (not fija_imantada or a.queda_en_play or a.parar_antes_cerrar
                            or len(a.squares) != 2 or not a.squares[1].startswith("D:")):
        ap.error("--soltar_en_park requiere un descarte imantado con regreso a PARK")
    if a.sin_centrado and (not fija_imantada or a.ibvs_general):
        ap.error("--sin_centrado requiere --centrar_casilla y --vision_hibrida sin --ibvs_general")
    if a.ibvs_general and not fija_imantada:
        ap.error("--ibvs_general requiere tablero imantado")
    if fija_imantada and not a.sin_centrado:
        reticula_general = a.ibvs_general or a.vision_hibrida / "ibvs_reticula.json"
        if not reticula_general.is_file():
            ap.error(f"falta la calibración de retícula de muñeca: {reticula_general}")
    if a.centrar_casilla:
        a.arco_continuo = True
        BASE.append("--centrar_casilla")
    if a.arco_continuo and (len(a.squares) != 2 or ":" in a.squares[0]):
        ap.error("el arco continuo requiere origen en tablero y destino")
    if a.mejorado and a.pieza != "pawn" and a.z_agarre is None: a.z_agarre = 26.0       # piezas altas: agarre bajo = mas alcance y mas altura libre bajo la pieza
    PARCHES = ROOT / ('reports/phase5_handeye/comp_destino_vs_recal.json' if a.mejorado else 'reports/phase5_handeye/comp_destino_vs.json')
    if a.mejorado:
        if not a.vecinos: raise SystemExit("--mejorado requiere --vecinos")
        BASE += ["--ganancias", str(ROOT / "reports/precision/tuning/g_piezas.json"), "--parches", str(PARCHES), "--interp", "4", "--optimizar", "--settle_tol_mm", "0.8", "--giro_speed", "1.0"]
        _mc = ROOT / "reports/centrado/modelo.json"
        if _mc.exists() and a.pieza in json.loads(_mc.read_text())["alturas_ref_mm"]: BASE += ["--centrar", a.color_pieza or "N"]
        BASE[BASE.index("--settle_s") + 1] = "2.0"
    salida_directa = a.via_play and (NIVEL_LEGADO > 0 or fija_imantada)
    if a.arco_continuo:
        BASE += ["--arco_continuo", "--ocupacion", json.dumps(a.ocupacion or {}, sort_keys=True), "--no_fast", *(["--salida_directa_park"] if salida_directa else [])]
    if a.vision_hibrida:
        if not a.arco_continuo or ("--centrar" not in BASE and not fija_imantada) or not a.via_play:
            ap.error("--vision_hibrida requiere arco continuo, centrado y ruta desde PARK")
        BASE += ["--vision_hibrida", str(a.vision_hibrida)]
    if a.sin_optimizar and "--optimizar" in BASE: BASE.remove("--optimizar")
    if a.centrado_rapido: BASE.append("--centrado_rapido")
    global PERFIL
    PERFIL = PERFILES[NIVEL_LEGADO] if (a.turno_rapido and a.centrado_rapido) else {}
    if PERFIL:
        if PERFIL.get("agil") and "--agil" not in BASE: BASE.append("--agil")
        for flag, clave in (("--settle_s", "settle"), ("--giro_speed", "giro"), ("--approach_speed", "approach"), ("--fast_servo", "fast_servo"), ("--fast_acc", "fast_acc")):
            if clave in PERFIL:
                if flag in BASE: BASE[BASE.index(flag) + 1] = PERFIL[clave]
                else: BASE += [flag, PERFIL[clave]]
        print(f"[perfil de velocidad: nivel {NIVEL_LEGADO}] " + " ".join(f"{k}={v}" for k, v in PERFIL.items()), flush=True)
    if a.open_margin is not None: BASE[BASE.index("--open_margin_mm") + 1] = str(a.open_margin)
    if a.parar_antes_cerrar: BASE.append("--stop_before_close")
    if a.vecinos:
        if a.color_pieza: BASE += ["--alinear_color", a.color_pieza]
        if a.alinear_modo: BASE += ["--alinear_modo", a.alinear_modo]
        BASE.append("--vertical"); BASE.append("--alinear"); BASE += ["--place_dz_mm", "0.0", "--precarga_mm", str(a.precarga_mm if a.precarga_mm is not None else 3.0), "--despegue_fuera_mm", "0.0"]                     # suelta con la base apoyada en el tablero (sin caida)
        if not a.descenso_articular: BASE[BASE.index("--joint_descent_r_mm") + 1] = "0"                       # subidas/bajadas en lazo CARTESIANO
        if a.open_margin is None:
            BASE[BASE.index("--open_margin_mm") + 1] = "4"      # todas las piezas igual (la torre se adelgazo, 27-nov)
        BASE[BASE.index("--speed") + 1] = "0.4"                                                                    # los tramos cartesianos pedirian > 0.6 r/s (limite del servo) y la guarda de lazo desbocado paraba el brazo
    rep = ROOT / "reports"; rep.mkdir(exist_ok=True); log = open(rep / "campana_log.txt", "a"); new = not (rep / "campana.csv").exists()
    csvf = open(rep / "campana.csv", "a", newline=""); w = csv.writer(csvf)
    if new: w.writerow(["hora", "origen", "destino", "tilt_deg", "dx_mm", "dy_mm", "err_mm", "parche_antes", "parche_despues", "estado"])
    if a.pieza != "pawn":                                                                  # agarre propio de cada tipo: a ~65 % de su altura sobre el tablero; limite de cierre = 55 % de su ancho maximo
        H = {"bishop": 54.5, "knight": 52.0, "queen": 55.0, "king": 63.5, "rook": 44.0}[a.pieza]; W = {"rook": 22.6, "knight": 22.9, "bishop": 20.0, "queen": 22.0, "king": 22.0}[a.pieza]
        BASE[BASE.index("--piece") + 1] = a.pieza; BASE[BASE.index("--grasp_z_mm") + 1] = str(round(TOP_MM + 0.65 * H, 1)); BASE += ["--close_gap_mm", str(round(0.55 * W, 1))]
    if a.vecinos and (a.pieza == "pawn" or a.z_agarre is not None): BASE[BASE.index("--grasp_z_mm") + 1] = str(round(TOP_MM + (a.z_agarre if a.z_agarre is not None else 26.0), 1))      # --z_agarre vale para cualquier pieza (va DESPUES del ajuste por tipo de pieza)
    if a.negras:                                                                           # sin servo visual ni aprendizaje de parches con la muneca; el agarre se verifica con el contacto del gripper
        for flag in ("--vs_pick", "--learn_src"):
            if flag in BASE: BASE.remove(flag)
    first_move = True
    cur = a.squares[0]                                                                         # casilla donde esta REALMENTE el peon (un destino omitido no la cambia)
    for dst in a.squares[1:]:
        src = cur
        if src == dst: continue
        sin_verif = a.rapido or a.arco_continuo or a.vision_hibrida
        pre = subprocess.run(['true'], capture_output=True, text=True) if sin_verif else subprocess.run([str(ROOT / "py.sh"), "camera_calib/ver_pieza.py", src, *([] if dst.startswith("D:") else ["--destino", dst])], cwd=ROOT, capture_output=True, text=True)       # comprobacion previa por RESTA DE FONDO (cualquier color)
        if not sin_verif and pre.returncode == 2: print(f"[{src}->{dst}] PARADO: {pre.stdout.strip().splitlines()[-1]}"); sys.exit(7)
        em = None if sin_verif else re.search(r"dx=([+-][\d.]+) mm, dy=([+-][\d.]+) mm", pre.stdout or "")
        src_err = [float(em.group(1)), float(em.group(2))] if em else [0.0, 0.0]                                   # donde esta REALMENTE el peon respecto al centro de su casilla (camara fija)
        if a.src_err and src == a.squares[0]: src_err = list(a.src_err)
        if em and math.hypot(*src_err) > 10.0:
            print(f"[{src}->{dst}] PARADO: el peon esta a {math.hypot(*src_err):.0f} mm del centro de {src} (dx {src_err[0]:+.1f}, dy {src_err[1]:+.1f} mm mundo; en la imagen fija: {abs(src_err[0]):.0f} mm a la {'izquierda' if src_err[0] > 0 else 'derecha'} y {abs(src_err[1]):.0f} mm {'arriba (hacia el robot)' if src_err[1] < 0 else 'abajo (lejos del robot)'}). Centralo (+-8 mm) y repito."); sys.exit(5)
        if pre.returncode != 0: print(f"[{src}->{dst}] PARADO: la camara fija NO ve el peon en {src} (¿esta ahi?). No muevo nada."); sys.exit(4)
        t0 = time.time(); extra = []
        fast = (not src.startswith("D:")) and (not dst.startswith("D:")) and abs("abcdefgh".index(src[0]) - "abcdefgh".index(dst[0])) <= 3                                      # columnas cercanas -> arco corto: transporte a 0.3 en vez de 0.15
        csrc = []
        if not a.centrar_casilla:
            pj = json.loads(PARCHES.read_text())
            if src in pj and isinstance(pj[src], list):
                csrc = ["--comp_src", *(str(round(pj[src][i] + src_err[i], 2)) for i in range(2))]
        if first_move and not a.solo_simular and not a.sin_park and not a.via_play: subprocess.run([str(ROOT / "py.sh"), "control/go_park.py", "--go", *(["--si_ya_park"] if a.turno_rapido else [])], cwd=ROOT, capture_output=True, text=True)       # pose de partida DETERMINISTA (solo en la 1a jugada: despues el brazo queda aparcado CON torque)
        if first_move and a.via_play and not a.solo_simular and not a.arco_continuo: ruta("play")
        first_move = False
        cache = json.load(open(CACHE)) if not a.arco_continuo and CACHE.exists() else {}; key = f"{src}-{dst}{'-mej' if a.mejorado else ''}{'' if a.pieza == 'pawn' else '-' + a.pieza}{'-simple' if a.sin_optimizar else ''}{'-play' if a.via_play else ''}"; ok_ = False; out = ""; rc = 1; extra = []
        def cfg_for(hov, tspeed):
            b = [x for x in BASE]; b[b.index("--extra_hover_mm") + 1] = str(hov); b[b.index("--transport_speed") + 1] = str(tspeed); return b
        # Cero simulación / búsqueda paralela: configuración directa por tipo de pieza.
        hover_def = "28" if a.pieza == "pawn" else "20"
        ts_def = str(round(min(PERFIL.get("tope_transporte", 0.32), 0.30), 2)) if PERFIL else "0.3"
        BASE_RUN = cfg_for(hover_def, ts_def)
        if fija_imantada:
            from pick_place_real import PIECE_W

            apertura_descenso_mm = 23.0 if a.pieza == "pawn" else round(PIECE_W[a.pieza] + 3., 1)
            BASE_RUN += ["--comp_mm", "-13.0", "-11.6", "--release_margin_mm", "2.5",
                         "--apertura_descenso_mm", str(apertura_descenso_mm)]
            if not a.sin_centrado:
                BASE_RUN += ["--ibvs_reticula_modelo", str(reticula_general)]
            if a.ibvs_ficha:
                BASE_RUN.append("--ibvs_ficha")
            if not a.queda_en_play and not a.parar_antes_cerrar:
                BASE_RUN.append("--regreso_directo_park")
            if a.soltar_en_park:
                BASE_RUN.append("--soltar_en_park")
        rc, out = 0, "PLAN DIRECTO (sin simulación)"
        tilt = None
        if a.solo_simular:
            if fija_imantada:
                ruta_alta = json.loads((ROOT / "reports/rutas/park_play_alto.json").read_text())
                pose = dict(zip(ruta_alta["juntas"], ruta_alta["raw"][0]), gripper=2700)
                rc, out = run([src, dst, *BASE_RUN, "--pose", json.dumps(pose)], log)
                if rc == PLAN_NO_DISPONIBLE:
                    print(next(l for l in out.splitlines() if l.startswith("PLAN NO DISPONIBLE:")), flush=True)
                    sys.exit(rc)
                if rc != 0:
                    motivo = next((linea.removeprefix("!!! DETENIDO: ").strip()
                                   for linea in out.splitlines() if linea.startswith("!!! DETENIDO: ")),
                                  "revisa reports/campana_log.txt")
                    print(f"[{src}->{dst}] PLAN RECHAZADO: {motivo}", flush=True)
                    sys.exit(7)
                print(f"[{src}->{dst}] PLAN OK (cinemática y altura de aproximación)", flush=True)
                cur = dst
                continue
            print(f"[{src}->{dst}] simulacion omitida (cero verificaciones) | no se mueve"); cur = dst; continue
        real = [src, dst, *BASE_RUN, *csrc, *extra, "--src_err", str(src_err[0]), str(src_err[1]),
                *([] if (a.rapido or a.negras or a.partida) else ["--auto_medir"]), "--go"]
        if a.vision_hibrida:
            with tempfile.TemporaryDirectory() as carpeta:
                captura = guardar_foto_fija(carpeta)
                if not salida_directa:
                    ruta("play")
                # En precision vuelve a la ruta habitual; directo solo en modo rapido.
                rc, out = run([*real, "--foto_fija", str(captura)], log)
                for linea in out.splitlines():
                    if linea.startswith(("FASE ", "FIJA: ", "IBVS ", "TRASLADO:", "REGRESO DIRECTO:",
                                         "DIAGNÓSTICO:")):
                        print(linea, flush=True)
        else:
            if a.arco_continuo and a.via_play and NIVEL_LEGADO == 0:
                ruta("play")
            rc, out = run(real, log)
        if fija_imantada and rc == PLAN_NO_DISPONIBLE:
            print(next(l for l in out.splitlines() if l.startswith("PLAN NO DISPONIBLE:")), flush=True)
            sys.exit(rc)
        m = re.search(rf"{dst}: casilla .*?dx=([+-][\d.]+) mm, dy=([+-][\d.]+) mm \(\|([\d.]+)\| mm\)", out); pa = re.search(rf"parche {dst}: \[(.*?)\] -> \[(.*?)\]", out)
        if rc != 0 and ">> " not in out and key in cache:                                     # la configuracion en cache ya no vale (p.ej. el peon esta algo desplazado): se borra y se repite la busqueda completa
            cache.pop(key, None); json.dump(cache, open(CACHE, "w")); print(f"[{src}->{dst}] la configuracion en cache ya no valia: borrada. Vuelve a lanzar el mismo comando (hara la busqueda completa)."); sys.exit(6)
        estado = "ok" if rc == 0 and m else ("jugada fallo" if rc != 0 else "medida fallida")
        w.writerow([time.strftime("%H:%M:%S"), src, dst, tilt and tilt.group(1), m and m.group(1), m and m.group(2), m and m.group(3), pa and pa.group(1), pa and pa.group(2), estado]); csvf.flush()
        if rc != 0:
            motivo = next((linea.removeprefix("!!! DETENIDO: ").strip()
                           for linea in out.splitlines() if linea.startswith("!!! DETENIDO: ")),
                          "revisa reports/campana_log.txt")
            print(f"[{src}->{dst}] PARADO: {motivo}", flush=True)
            sys.exit(1)
        if a.parar_antes_cerrar:
            if not a.vision_hibrida:
                for linea in out.splitlines():
                    if linea.startswith("DIAGNÓSTICO:"):
                        print(linea, flush=True)
            return
        if a.via_play and rc == 0 and "--regreso_directo_park" not in real:
            if fija_imantada and not a.queda_en_play:
                ruta("park", mantener_par=True)
            else:
                ruta("play")
                if not a.queda_en_play:
                    ruta("park")
        if a.rapido or a.negras or a.partida:                                              # modo partida: sin medida, el peon se da por colocado
            cur = dst; print(f"[{src}->{dst}] hecho | {time.time()-t0:.0f} s", flush=True); continue
        if not m: print(f"[{src}->{dst}] PARADO: no pude medir el destino (¿tocaron el peon?). Reviso antes de seguir."); sys.exit(2)
        try:                                                                                 # el HUB (parche bloqueado y bueno) actua de INSTRUMENTO: si el peon llega al hub con error e, es que se agarro desplazado e en el origen -> parche de la casilla origen += 0.8*e
            pj_ = json.load(open(ROOT / 'reports/phase5_handeye/comp_destino_vs.json'))
            if dst in pj_.get("bloqueadas", []) and src not in pj_.get("bloqueadas", []) and src in pj_ and isinstance(pj_[src], list):
                old_ = list(pj_[src]); pj_[src] = [round(old_[0] + 0.8 * float(m.group(1)), 1), round(old_[1] + 0.8 * float(m.group(2)), 1)]
                pj_.setdefault("historial_" + src, []).append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), origen="error en el hub", usado=old_, error_hub=[float(m.group(1)), float(m.group(2))], nuevo=pj_[src])); json.dump(pj_, open(ROOT / 'reports/phase5_handeye/comp_destino_vs.json', "w"), indent=1, ensure_ascii=False)
                print(f"[{src}->{dst}] parche de {src} (agarre) corregido con el error del hub: {old_} -> {pj_[src]}", flush=True)
        except Exception as e_: print(f"(no se pudo corregir el parche de {src}: {e_})")
        cur = dst
        print(f"[{src}->{dst}] tilt {tilt and tilt.group(1)} deg | error {m.group(3)} mm (dx {m.group(1)}, dy {m.group(2)}) | parche {pa and pa.group(1)} -> {pa and pa.group(2)} | {time.time()-t0:.0f} s", flush=True)
        if float(m.group(3)) > a.max_err_mm and not a.no_stop_err: print(f"[{src}->{dst}] PARADO: error {m.group(3)} mm > {a.max_err_mm} mm; el peon queda en {dst} para revisar."); sys.exit(3)

if __name__ == "__main__": main()
