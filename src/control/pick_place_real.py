#!/usr/bin/env python3
"""PICK & PLACE REAL de UNA pieza, por ETAPAS, con nuestro bus (sin LeRobot) y seguros. Por defecto solo SIMULA/valida (no toca el robot).

  ./py.sh control/pick_place_real.py d5 d4 --piece pawn                       # plan + simulacion (sin hardware)
  ./py.sh control/pick_place_real.py d5 d4 --piece pawn --go --until "a hover origen"          # etapa 1: ir a hover sobre la pieza (abre gripper)
  ./py.sh control/pick_place_real.py d5 d4 --piece pawn --go --from_label descenso --until cerrar   # etapa 2: descender y cerrar
  ./py.sh control/pick_place_real.py d5 d4 --piece pawn --go --from_label "ascenso con pieza" --until retirada   # etapa 3: transportar, soltar, retirar
Etiquetas: a hover origen | descenso | cerrar | ascenso con pieza | transporte | descenso destino | soltar | retirada

Compensacion del TCP: el punto real de los pads cae ~(+15,+15) mm del que cree el modelo (medido en b2; PROVISIONAL, valido cerca del centro del tablero).
Se aplica como --comp_mm X Y sumado a origen y destino. Seguros: par limitado, guard de corriente/temperatura CONFIRMADO, verificacion de agarre por el recorrido del gripper
(llega al limite 3900 sin parar = no hay pieza), parada = SOSTENER posicion (el gripper no se abre si lleva pieza). Las demas piezas del tablero NO se comprueban."""
import argparse, csv, json, sys, time
from copy import copy
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "camera_calib"))
from so101_kin import SO101Kin, load_config, HERE
from chess_board import Board
from controller import ClosedLoopController, JointSegment, TrackingClock, pose_estable
from tasks import plan_pick_place
from aproximacion_directa import DirectSegment, altura_minima_preagarre, plan_directo, plan_regreso_directo, fase_confirmada, limitar_referencia
from mirror_raw_readonly import IDS, ARM, CAL, to_model
from random_squares import Driver, q_to_raw
from arranque_calibrado import leer_arranque
from confirmaciones import PLAN_NO_DISPONIBLE, confirmar_cierre
from calibrate_zero_readonly import Contact
from refine import refine
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'camera_calib'))
import handeye_capture as HC
import vs_pick as VS
import vs_band as VB
from controller import Segment, ArcSegment, VSSegment
from arco_continuo import ARCO, HOLGURA, con_arco, geometria_pieza, referenciar_pieza
import live_status


class PreagarreBajo(RuntimeError):
    """Los dedos no tienen altura suficiente para corregir en XY."""


G_REF, OPEN_MIN, CLOSE_MAX = 3917.8, 460, 3900          # raw gripper: 3917.8 - g*4096/(2pi); abierto >= 460, cierre operativo <= 3900
GRIP_ACC, GRIP_SPEED, GRIP_TQ = 12, 600, 250            # verificados por el usuario (abrir / mover)
GRIP_SPEED_CLOSE, GRIP_TQ_CLOSE, PRELOAD, SOFT_RAW = 150, 60, 8, 3185   # SOFT_RAW: punto de agarre suave medido con el usuario en el peon de h8 (2026-11-14): par 60, sin tension   # CERRAR SUAVE: mas lento, par limitado y, al tocar la pieza, objetivo = posicion de contacto + PRELOAD cuentas (no sigue empujando)
# ancho maximo de cada pieza en el tramo que queda entre los pads (desde 6.5 mm sobre el tablero), medido en las mallas de la escena (mm)
PIECE_W = {"pawn": 19.9, "rook": 22.6, "knight": 22.9, "bishop": 20.0, "queen": 22.0, "king": 22.0}    # torre: NO reducir (27-nov, con 18.5 = apertura 22.5 un dedo la piso al bajar y salio disparada)
LABELS = ["a hover origen", "descenso", "cerrar", "ascenso con pieza", "transporte", "descenso destino", ARCO, "soltar", "retirada"]


def g_to_raw(g): return int(round(np.clip(G_REF - g * 4096.0 / (2 * np.pi), OPEN_MIN, CLOSE_MAX)))


FAST_LABELS = ("a hover origen", "transporte")
FREE_LABELS = ("subir seguro", "giro alto")          # movimientos SIN pieza, altos: con --giro_speed van en modo rapido


class _PoseDriver:
    """para SIMULAR sin abrir el puerto serie: devuelve la pose dada (permite varias simulaciones en paralelo)."""
    def __init__(self, raw): self.raw = raw
    def r2(self, i, a): return self.raw[next(n for n, k in IDS.items() if k == i)]
    def close(self): pass


def simulate(S, q_start, speed, dt, kin, cfg, cp, board, tspeed=None, aspeed=None, fscale=1.0, gspeed=None, holgura=None):
    """seguimiento ideal (q_meas = q_cmd) para validar limites, velocidades y altura minima ANTES de mover."""
    ctrl = ClosedLoopController(kin, cfg); ctrl.reset(q_start); q = np.array(q_start, float); out = []
    for seg in S:
        speed_s = (tspeed if (tspeed and seg.label == "transporte") else (aspeed if (aspeed and seg.label == "a hover origen") else speed)); speed_s = 1.0 if getattr(seg, 'sampled', False) else (gspeed if (gspeed and seg.label in FREE_LABELS) else speed_s); n = int(np.ceil(seg.T / speed_s / dt)); zmin, dqmax = 1e9, 0.0
        ctrl.vmax = cfg["control"]["closed_loop"]["max_cart_speed"] * (fscale if seg.label in FAST_LABELS else 1.0); ctrl.dqmax = cfg["control"]["closed_loop"]["max_joint_speed"] * (fscale if seg.label in FAST_LABELS else 1.0)
        for i in range(n):
            t = (i + 1) * dt * speed_s
            if isinstance(seg, JointSegment): qc = seg.sample_q(t); ctrl.q_cmd = qc.copy()
            else: p_ref, v_ref, z_ref, x_ref = seg.sample(t); qc, _ = ctrl.step(q, p_ref, v_ref * speed_s, z_ref, x_ref, dt)
            dqmax = max(dqmax, float(np.max(np.abs(qc - q))) / dt); q = qc
            if holgura is not None:
                dist, casilla, base = holgura.revisar(q, seg.label)
                if dist is not None and dist < HOLGURA:
                    raise RuntimeError(f"{seg.label}: la trayectoria simulada queda a {dist * 1000:.1f} mm de {casilla}")
                if base is not None and base < -0.001:
                    raise RuntimeError(f"{seg.label}: la pieza cruza el tablero en la trayectoria simulada")
            if i % 4 == 0: zmin = min(zmin, cp(np.r_[q[:4], q[4]])[2])
        if holgura is not None and seg.label == ARCO:
            _, _, base = holgura.geometria_pieza(*kin.fk(q))
            if not 0.0 <= base <= 0.001:
                raise RuntimeError(f"suelta: el controlador simulado deja la base a {base * 1000:.2f} mm")
        out.append(dict(label=seg.label, n=n, zmin=zmin, dq=dqmax, q_end=q.copy(), tcp=kin.fk(q)[0] * 1000, lim_ok=bool(np.all(q > kin.lo) and np.all(q < kin.hi))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--piece", default="pawn", choices=["pawn", "rook", "knight", "bishop", "queen", "king"])
    ap.add_argument("--separate_tilts", action="store_true", help="inclinacion propia en origen y destino"); ap.add_argument("--speed", type=float, default=0.5); ap.add_argument("--hz", type=float, default=20)
    ap.add_argument("--comp_mm", type=float, nargs=2, default=[-16.4, -13.3], help="correccion del TCP (mm, mundo) sumada a origen y destino")
    ap.add_argument("--comp_map", action="store_true", help="compensacion por casilla del mapa afin medido con ChArUco (reports/phase5_handeye/comp_map.json); valida solo con herramienta vertical, radio <= ~230 mm")
    ap.add_argument("--min_clear_grasp_mm", type=float, default=4.0, help="holgura minima del punto mas bajo del gripper sobre el tablero en las etapas a altura de agarre (mm)")
    ap.add_argument("--transport_speed", type=float, default=None, help="factor de velocidad SOLO para la etapa de transporte (si falta, --speed)")
    ap.add_argument("--settle_s", type=float, default=0.8, help="tiempo maximo extra al final de cada etapa para que el TCP converja (con los encoders)"); ap.add_argument("--settle_tol_mm", type=float, default=1.5)
    ap.add_argument("--lead_stop_deg", type=float, default=10.0, help="PARO si la orden del controlador cartesiano se separa mas de estos grados de la posicion medida durante 3 ciclos seguidos (lazo desbocado)")
    ap.add_argument("--realign_deg", type=float, default=3.0); ap.add_argument("--realign_mm", type=float, default=6.0)
    ap.add_argument("--closing", default="world", choices=["world", "tangential"], help="eje de cierre de los pads: world = fijo a lo largo de X; tangential = horizontal y perpendicular al plano radial (caras de los pads verticales al inclinar)")
    ap.add_argument("--vs_pick", action="store_true", help="SERVO VISUAL: antes de bajar a recoger, centra lateralmente la pieza (blanca) entre los pads con la camara de muneca y desplaza las etapas del origen")
    ap.add_argument("--vs_gain", type=float, default=0.7); ap.add_argument("--vs_tol_mm", type=float, default=0.8); ap.add_argument("--vs_iters", type=int, default=4); ap.add_argument("--vs_max_step_mm", type=float, default=6.0)
    ap.add_argument("--grasp_z_mm", type=float, default=None, help="altura ABSOLUTA del TCP al agarrar (por defecto 31.5 mm); mas alto = agarra por mas arriba del cuello del peon")
    ap.add_argument("--joint_descent_r_mm", type=float, default=0.0, help="si >0: los descensos/ascensos cuyo radio al eje de pan supera este valor se hacen por INTERPOLACION ARTICULAR (IK en el destino) + refinado con encoders, en vez del lazo cartesiano (inestable lejos de la base)")
    ap.add_argument("--via_radius_mm", type=float, default=None, help="transporte en ARCO alrededor del eje de pan pasando a este radio (mm) en la mitad (evita pasar cerca de la base)")
    ap.add_argument("--comp_src", type=float, nargs=2, default=None, help="correccion propia del ORIGEN (si falta, --comp_mm)"); ap.add_argument("--comp_dst", type=float, nargs=2, default=None, help="correccion propia del DESTINO (si falta, --comp_mm)")
    ap.add_argument("--extra_hover_mm", type=float, default=15.0)
    ap.add_argument("--release_margin_mm", type=float, default=8.0, help="apertura al SOLTAR = ancho de la pieza + este margen (mas cerrada que la de agarre: el peon ya esta centrado entre los pads y hay piezas vecinas)"); ap.add_argument("--open_margin_mm", type=float, default=12.0, help="apertura del gripper = ancho de la pieza + este margen (NUNCA abrir al maximo: golpearia piezas vecinas)")
    ap.add_argument("--auto_medir", action="store_true", help="al terminar: aparcar, medir el destino con la camara fija y actualizar el parche"); ap.add_argument("--vs_abort_mm", type=float, default=4.0, help="si tras el servo del hover el error sigue por encima, se aborta antes de bajar"); ap.add_argument("--vs_hover", action="store_true", help="servo visual TAMBIEN en el hover (desactivado por defecto: a esa altura la columna de referencia depende de la profundidad por paralaje y el servo se equivoca decenas de mm; el servo fiable es a altura de agarre)"); ap.add_argument("--src_err", type=float, nargs=2, default=[0.0, 0.0], help="posicion real medida del peon respecto al centro de su casilla (mm, mundo); comp_src = parche + src_err"); ap.add_argument("--learn_src", action="store_true", help="tras centrar el agarre con el servo, guarda la compensacion corregida de la casilla ORIGEN en comp_destino_vs.json"); ap.add_argument("--vs_v_ref", type=float, default=252.0, help="fila (px) del centroide del peon a altura de agarre cuando esta bien agarrable (medida en agarres buenos)"); ap.add_argument("--vs_depth_max_mm", type=float, default=6.0); ap.add_argument("--vs_depth_gate_mm", type=float, default=3.0); ap.add_argument("--vs_close_tol_mm", type=float, default=2.0, help="puerta: error maximo del servo a altura de agarre para permitir cerrar"); ap.add_argument("--vs_d0_mm", type=float, default=17.0, help="distancia camara-peon a altura de agarre en el modelo de escala px/mm = s0*d0/(d0+h)"); ap.add_argument("--no_fast", action="store_true", help="desactiva el modo RAPIDO de aproximacion y transporte (servos a velocidad normal)"); ap.add_argument("--approach_speed", type=float, default=1.2, help="factor de velocidad de la etapa de aproximacion (hover origen) en modo rapido"); ap.add_argument("--fast_servo", type=int, default=1800, help="registro de velocidad de los servos (pasos/s) en aproximacion y transporte; en el resto se vuelve a 400 (~0.6 rad/s)"); ap.add_argument("--fast_acc", type=int, default=100, help="aceleracion de los servos en modo rapido (x100 pasos/s2); normal 20"); ap.add_argument("--fast_rate", type=float, default=2.6, help="limite rad/s del lazo en etapas rapidas"); ap.add_argument("--fast_scale", type=float, default=3.0, help="multiplicador de los limites cartesiano/articular del controlador en etapas rapidas"); ap.add_argument("--use_patches", action="store_true", help="usar los parches de destino aprendidos (comp_destino_vs.json) aunque no haya servo visual (--vs_pick)"); ap.add_argument("--close_gap_mm", type=float, default=11.0, help="limite de cierre del gripper (apertura entre pads, mm): MENOR que el ancho de la pieza en el punto de agarre, asi si hay pieza el gripper se DETIENE antes (contacto) y si llega al limite no hay nada entre los pads"); ap.add_argument("--no_contact_gate", action="store_true"); ap.add_argument("--no_lift_gate", action="store_true", help="desactiva la puerta de verificacion tras el ascenso"); ap.add_argument("--vs_discrete", action="store_true", help="usar el servo visual antiguo (mirar-mover-esperar)"); ap.add_argument("--vs_k", type=float, default=2.5, help="ganancia del servo continuo (1/s)"); ap.add_argument("--vs_vmax_mm_s", type=float, default=25.0); ap.add_argument("--vs_timeout_s", type=float, default=10.0); ap.add_argument("--vs_max_total_mm", type=float, default=45.0); ap.add_argument("--stop_before_close", action="store_true"); ap.add_argument("--allow_any_start", action="store_true", help="arrancar el hover desde cualquier pose actual (la simulacion ya parte de la pose real)")
    ap.add_argument("--ganancias", default=None, help="json {junta: {P,D,I}}: se aplica solo durante la jugada y se restauran las originales al terminar")
    ap.add_argument("--interp", type=int, default=1, choices=range(1, 7), help="ordenes intermedias por ciclo (4 = ~120 Hz), las 5 juntas en un paquete")
    ap.add_argument("--parches", default=None, help="json de compensacion por casilla (por defecto comp_destino_vs.json)")
    ap.add_argument("--optimizar", action="store_true", help="trayectoria optimizada (opt_trayectoria.py) entre el despegue y la suelta; requiere --vertical y --precarga_mm")
    ap.add_argument("--from_label", default=LABELS[0]); ap.add_argument("--until", default=LABELS[-1])
    ap.add_argument("--go", action="store_true"); ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--despegue_fuera_mm", type=float, default=0.0, help="compensacion anticipada del tiron al despegar: los primeros 10 mm de subida se ordenan este margen hacia FUERA (radial)"); ap.add_argument("--precarga_mm", type=float, default=0.0, help="agarre: bajar este margen de mas y subir al punto de agarre antes de cerrar (precarga de la holgura de los engranajes: evita el tiron hacia atras al despegar)"); ap.add_argument("--place_dz_mm", type=float, default=2.0, help="altura del TCP al SOLTAR respecto a la del agarre (mm); 2 por defecto; negativo = la base queda apoyada en el tablero"); ap.add_argument("--vertical", action="store_true", help="hover justo ENCIMA del punto (descensos/ascensos verticales puros): imprescindible con piezas vecinas"); ap.add_argument("--alinear", action="store_true", help="antes de cerrar, medir con la camara de muneca el desfase RADIAL de la pieza respecto a los pads y corregirlo"); ap.add_argument("--alinear_color", choices=["N", "B"], default=None, help="color de la pieza para el detector de alineacion"); ap.add_argument("--alinear_umbral_mm", type=float, default=0.8); ap.add_argument("--alinear_modo", choices=["agarre", "destino"], default="destino", help="agarre = mover el TCP antes de cerrar; destino = no mover y compensar el desfase al soltar (por defecto)");  ap.add_argument("--alinear_max_mm", type=float, default=7.0); ap.add_argument("--no_hold_gate", action="store_true"); ap.add_argument("--hold_min_mA", type=float, default=40.0); ap.add_argument("--hold_drop", type=float, default=0.65); ap.add_argument("--torque", type=int, default=400); ap.add_argument("--max_current_mA", type=float, default=600)
    ap.add_argument("--max_temp", type=int, default=60); ap.add_argument("--max_step_rad", type=float, default=0.04, help="(obsoleto si se usa --max_rate)"); ap.add_argument("--max_rate", type=float, default=1.0, help="rad/s maximos por junta enviados a los servos (limite POR TIEMPO REAL, no por ciclo)")
    ap.add_argument("--centrar", default=None, choices=["N", "B"], help="CENTRADO LATERAL con la camara de muneca desde el hover, antes de bajar"); ap.add_argument("--centrar_max_mm", type=float, default=12.0)
    ap.add_argument("--giro_speed", type=float, default=None, help="factor de velocidad (modo rapido) de los movimientos altos sin pieza: subir seguro y giro alto")
    ap.add_argument("--agil", action="store_true", help="movimientos agiles: sin esperas ni correcciones donde no hace falta precision; al cerrar y soltar el brazo NO se mueve; subidas y retirada mas rapidas")
    ap.add_argument("--centrado_rapido", action="store_true", help="con --centrar: sobre la pieza se mide en cuanto el brazo esta quieto (sin esperar convergencia) y con 2 imagenes en vez de 3")
    ap.add_argument("--pose", default=None, help="json {junta: raw} para simular sin leer el robot (no vale con --go)")
    ap.add_argument("--arco_continuo", action="store_true", help="flujo de seis pasos con un traslado continuo")
    ap.add_argument("--ocupacion", type=json.loads, default={}, help='piezas vecinas por casilla (opcional en modo sin verificación)')
    ap.add_argument("--captura_unica", type=Path, help="usa un fotograma en el arco y guarda la imagen y la pose en esta carpeta")
    ap.add_argument("--servo_hibrido", type=Path, help="cierra PBVS en la fija e IBVS en la muñeca antes del agarre")
    ap.add_argument("--vision_hibrida", type=Path, help="referencia World de la fija para look-and-move e IBVS de muñeca")
    ap.add_argument("--foto_fija", type=Path, help="fotograma de preagarre tomado antes de entrar al tablero")
    ap.add_argument("--reanudar_agarre", action="store_true", help="reanudar desde preagarre validado: cerrar, arco, soltar y retirar sin repetir centrado")
    ap.add_argument("--modelo_agarre_local", type=Path, default=Path(__file__).resolve().parents[1] / "reports/centrado/agarre_local.json", help="calibracion de centrado final a altura de agarre")
    ap.add_argument("--solo_centrado_final", action="store_true", help="usar el preagarre nominal sin correccion visual alta; exige calibracion local final")
    ap.add_argument("--centrado_final", action="store_true", help="EXPERIMENTAL: activar centrado local final; requiere calibracion local valida")
    ap.add_argument("--salida_directa_park", action="store_true", help="PARK -> elevar sin pan -> girar alto -> hover, sin pasar por PLAY")
    ap.add_argument("--solo_aproximacion", action="store_true", help="diagnostico de salida directa: detenerse sobre la pieza, sin IBVS, descenso ni cierre")
    ap.add_argument("--centrar_casilla", action="store_true", help="Tablero imantado: objetivo XY geometrico de casilla sin detectar centro de pieza")
    ap.add_argument("--ibvs_peon_modelo", type=Path, help="Corrige el preagarre de un peón negro con el modelo IBVS validado para su casilla")
    ap.add_argument("--ibvs_reticula_modelo", type=Path, help="Alinea la pinza con el centro magnético de la casilla desde la muñeca")
    ap.add_argument("--ibvs_ficha", action="store_true", help="Centra por la base visible de la ficha desde la muñeca")
    ap.add_argument("--transferir_ibvs_peon", action="store_true", help="transfiere la referencia local del peón conservando altura e inclinación")
    ap.add_argument("--apertura_descenso_mm", type=float, help="apertura estrecha para el descenso centrado por casilla")
    ap.add_argument("--solo_ibvs", action="store_true", help="termina arriba tras comprobar el centrado con la apertura de descenso")
    ap.add_argument("--regreso_directo_park", action="store_true", help="eleva, gira y termina en PARK al completar el movimiento")
    ap.add_argument("--soltar_en_park", action="store_true", help="suelta la captura después de llegar a la pose PARK")
    a = ap.parse_args()
    color_ficha = a.alinear_color
    usa_ibvs = bool(a.ibvs_peon_modelo or a.ibvs_reticula_modelo)
    descenso_geometrico = a.centrar_casilla and a.apertura_descenso_mm is not None and not usa_ibvs
    verifica_preagarre = usa_ibvs or descenso_geometrico
    if a.transferir_ibvs_peon and not a.ibvs_peon_modelo:
        ap.error("la transferencia requiere --ibvs_peon_modelo")
    if a.apertura_descenso_mm is not None and not verifica_preagarre:
        ap.error("la apertura estrecha requiere centrado por casilla")
    if a.ibvs_peon_modelo and (not a.centrar_casilla or a.piece != "pawn" or a.reanudar_agarre):
        ap.error("--ibvs_peon_modelo requiere peón negro y --centrar_casilla")
    if a.ibvs_reticula_modelo and (not a.centrar_casilla or a.reanudar_agarre or a.apertura_descenso_mm is None):
        ap.error("--ibvs_reticula_modelo requiere centrado por casilla y apertura de descenso")
    if a.ibvs_ficha and (not a.ibvs_reticula_modelo or not a.vision_hibrida or a.ibvs_peon_modelo):
        ap.error("--ibvs_ficha requiere calibración de muñeca y referencia de la cámara fija")
    if a.solo_ibvs and (not usa_ibvs or a.apertura_descenso_mm is None):
        ap.error("--solo_ibvs requiere una calibración IBVS y apertura de descenso")
    por_fases = a.apertura_descenso_mm is not None
    if a.regreso_directo_park and (not por_fases or not a.salida_directa_park or a.solo_ibvs or a.stop_before_close):
        ap.error("el regreso directo requiere el flujo completo por fases con salida directa")
    if a.soltar_en_park and (not a.centrar_casilla or not a.regreso_directo_park
                            or not a.dst.startswith("D:") or a.solo_aproximacion
                            or a.from_label != LABELS[0] or a.until != LABELS[-1]):
        ap.error("la suelta en PARK requiere la secuencia completa de captura")
    if a.centrar_casilla:
        a.arco_continuo = True
        if a.servo_hibrido:
            ap.error("--centrar_casilla no admite PBVS del marcador de la pinza")
        a.centrar = a.alinear_color = None
        a.centrado_final = a.solo_centrado_final = a.alinear = a.comp_map = False
        a.src_err = [0., 0.]
        a.vs_pick = a.vs_hover = a.use_patches = a.learn_src = a.auto_medir = False
        print("CENTRADO CASILLA: XY geometrico del tablero" + (" con refinamiento IBVS" if usa_ibvs else "; sin correcciones por imagen de pieza"), flush=True)
    if a.solo_aproximacion:
        if not a.salida_directa_park or a.reanudar_agarre:
            ap.error("--solo_aproximacion requiere salida directa y no permite reanudar agarre")
        a.until = "a hover origen"
    if a.salida_directa_park and not a.arco_continuo:
        ap.error("--salida_directa_park requiere --arco_continuo")
    if a.pose and a.go: raise SystemExit("--pose solo sirve para simular")
    if a.captura_unica is not None and not (a.arco_continuo and a.centrar):
        ap.error("--captura_unica requiere --arco_continuo y --centrar")
    if a.reanudar_agarre:
        if not a.arco_continuo or a.stop_before_close or a.servo_hibrido or a.vision_hibrida:
            ap.error("--reanudar_agarre requiere arco continuo, sin centrado hibrido ni parada previa")
        a.from_label, a.until = "cerrar", "retirada"
        a.centrar = None
    if a.solo_centrado_final:
        a.centrado_final = True
    if a.centrado_final and not a.arco_continuo:
        ap.error("--centrado_final requiere --arco_continuo")
    if a.solo_centrado_final and (not a.arco_continuo or a.servo_hibrido or a.vision_hibrida):
        ap.error("--solo_centrado_final requiere arco continuo sin otro modo hibrido")
    hibrido = a.servo_hibrido or (a.vision_hibrida and not a.centrar_casilla)
    if hibrido and (not a.arco_continuo or not a.centrar or a.captura_unica or (a.vision_hibrida and a.servo_hibrido)):
        ap.error("usa un solo modo híbrido con --arco_continuo --centrar N|B y varias imágenes")
    if a.foto_fija and not a.vision_hibrida:
        ap.error("--foto_fija requiere --vision_hibrida")
    if a.vision_hibrida:
        from servo_hibrido import BaseFija, foto
    if hibrido:
        from servo_hibrido import PBVS, IBVS, foto
        pbvs = PBVS(json.loads(a.servo_hibrido.read_text())) if a.servo_hibrido else None
        ibvs = IBVS(a.piece)
    arco_agil = a.arco_continuo and a.agil
    ritmo_arco = (1.65 if a.vision_hibrida else 1.4) if arco_agil else 1.0
    if a.arco_continuo:
        a.precarga_mm = 0.0  # Un descenso termina directamente en la pose de cierre.
    if a.arco_continuo:
        if a.ocupacion is None:
            a.ocupacion = {}
        casillas = {f + r for f in "abcdefgh" for r in "12345678"}
        if a.src not in casillas or (a.dst not in casillas and not a.dst.startswith("D:")):
            ap.error("el arco continuo requiere origen en tablero y destino en tablero o descarte")
        if a.go and not (a.reanudar_agarre or a.solo_aproximacion) and (a.from_label, a.until) != (LABELS[0], LABELS[-1]):
            ap.error("el arco físico se ejecuta como secuencia completa")
        a.vertical, a.optimizar, a.alinear, a.vs_pick = True, False, False, False
        a.precarga_mm = a.joint_descent_r_mm = 0.0
        a.settle_tol_mm = min(a.settle_tol_mm, 0.5)
        if arco_agil:
            a.no_fast = True
    cfg = load_config(); cal = json.loads(CAL.read_text()); kin = SO101Kin(cfg=cfg); cp = Contact(kin)
    board = Board(cfg, cfg["real_robot"].get("plays", "white"))
    reticula = None
    preagarre_reticula = None
    if a.ibvs_reticula_modelo:
        from ibvs_casilla import IBVSCasilla
        reticula, camara_tcp, preagarres = IBVSCasilla.desde_calibracion(board, a.ibvs_reticula_modelo)
        preagarre_reticula = preagarres.get(a.src, {}).get(a.piece)
    local_grasp = None
    if a.centrar_casilla and a.comp_src is None:
        local_grasp = cfg["board"].get("grasp_by_square", {}).get(a.src, {}).get(a.piece)
        if local_grasp is not None:
            a.comp_src = local_grasp["xy_offset_mm"]
            grasp_z_mm = board.top_z * 1000 + local_grasp["tcp_height_above_board_mm"]
            if a.grasp_z_mm is not None:
                a.place_dz_mm += a.grasp_z_mm - grasp_z_mm
            a.grasp_z_mm = grasp_z_mm
            a.closing = "tangential"
            print(f"AGARRE MEDIDO {a.src}/{a.piece}: corrección XY {a.comp_src} mm, TCP Z {grasp_z_mm:.1f} mm")
    piezas = json.loads((HERE.parents[1] / "hardware/model/pieces_info.json").read_text())
    piece_h = piezas[a.piece]["height_m"]
    ref_peon = J_peon = inclinacion_preagarre = None
    if usa_ibvs:
        from orientacion_radial import inclinar_sobre_eje_de_cierre, transportar_orientacion
        from lectura_ibvs import LecturaIBVSInestable, medir_en_ventana, medir_estable
        from servo_hibrido import foto as foto_peon
    if a.ibvs_ficha:
        from ibvs_ficha import TOLERANCIA_XY_M, alineacion_valida, medir_base, paso_centrado_agarre
    if a.ibvs_peon_modelo:
        from ibvs_peon import cargar_modelo, error_visual_mm, medir_peon
        ref_peon, J_peon = cargar_modelo(a.ibvs_peon_modelo, a.src, transferir=a.transferir_ibvs_peon)
        ref_p = np.asarray(ref_peon["tcp_mm"]) / 1000
        ref_R = np.asarray(ref_peon["rotacion"])
        if ref_p.shape != (3,) or ref_R.shape != (3, 3) or not np.isfinite(ref_p).all() or not np.isfinite(ref_R).all() or not .065 <= ref_p[2] <= .100:
            raise ValueError("Pose de referencia IBVS inválida")
        a.grasp_z_mm = a.grasp_z_mm if a.grasp_z_mm is not None else 32.0
        a.closing = "tangential"
        inclinacion_preagarre = float(np.degrees(np.arccos(np.clip(-ref_R[2, 2], -1, 1))))
        altura_minima = max(.030, board.top_z + piece_h + .017 - a.grasp_z_mm / 1000)
        a.extra_hover_mm = (ref_p[2] - a.grasp_z_mm / 1000 - altura_minima) * 1000
        apertura_ref_raw = ref_peon.get("gripper_raw", 2696)
        a.open_margin_mm = .8 + 14.4 * (G_REF - apertura_ref_raw) * 2 * np.pi / 4096 - PIECE_W[a.piece]
    elif preagarre_reticula is not None:
        a.grasp_z_mm = float(preagarre_reticula["agarre_tcp_mm"])
        inclinacion_preagarre = float(preagarre_reticula["inclinacion_deg"])
        altura_tcp = float(preagarre_reticula["altura_tcp_mm"])
        apertura_raw = int(preagarre_reticula["apertura_raw"])
        if not (25. <= a.grasp_z_mm <= 55. and 0. <= inclinacion_preagarre <= 40.
                and 65. <= altura_tcp <= 100. and 2500 <= apertura_raw <= 2800):
            raise ValueError(f"Pose de preagarre de retícula inválida en {a.src}")
        altura_minima_mm = max(30., (board.top_z + piece_h + .017) * 1000 - a.grasp_z_mm)
        a.extra_hover_mm = altura_tcp - a.grasp_z_mm - altura_minima_mm
        a.open_margin_mm = .8 + 14.4 * (G_REF - apertura_raw) * 2 * np.pi / 4096 - PIECE_W[a.piece]
        if a.comp_src is None:
            a.comp_src = preagarre_reticula.get("comp_origen_mm")
        print(f"IBVS {a.src}: preagarre calibrado a Z {altura_tcp:.1f} mm", flush=True)
    elif reticula is not None:
        # Altura para que los dedos pasen por encima de la propia pieza al corregir XY.
        a.extra_hover_mm = max(9., a.extra_hover_mm)
    soft_raw = g_to_raw((a.close_gap_mm - 0.8) / 14.4)                                                  # limite de cierre (contacto si la pieza esta entre los pads)
    open_gap = PIECE_W[a.piece] + a.open_margin_mm; g_open = (open_gap - 0.8) / 14.4; g_rel = (PIECE_W[a.piece] + a.release_margin_mm - 0.8) / 14.4           # separacion de pads = 0.8 + 14.4*g (mm, medida del usuario)
    g_descenso = g_open
    if a.apertura_descenso_mm is not None:
        apertura_maxima = 24. if a.piece == "pawn" else PIECE_W[a.piece] + 4.
        if not PIECE_W[a.piece] + 2 <= a.apertura_descenso_mm <= min(apertura_maxima, open_gap):
            ap.error("la apertura de descenso no cuadra con el ancho de la pieza")
        g_descenso = (a.apertura_descenso_mm - .8) / 14.4
        g_rel = min(g_rel, g_descenso)
    if descenso_geometrico:
        # Abre con la separación de descenso durante la elevación inicial.
        g_open = g_descenso
        open_gap = a.apertura_descenso_mm
        a.open_margin_mm = open_gap - PIECE_W[a.piece]
    if ref_peon is not None and not (8 <= a.extra_hover_mm <= 40 and 2500 <= g_to_raw(g_open) <= 2800):
        raise ValueError("Altura o apertura fuera del rango de IBVS de preagarre")
    if ref_peon is None:
        apertura_ref_raw = g_to_raw(g_open)
    cfg['control']['grasp']['open_cmd_rad'] = g_open
    dt = 1.0 / a.hz; comp = np.array(a.comp_mm) / 1000.0; comp3 = np.array([a.comp_mm[0], a.comp_mm[1], 0.0]) / 1000.0
    d = _PoseDriver(json.loads(a.pose)) if a.pose else Driver(a.port); ids = {n: IDS[n] for n in IDS}; hold = False; post = False; gains_orig = {}
    plan_en_curso = False
    try:
        raw0 = leer_arranque(d, ids, ARM, cal) if a.go else {n: d.r2(i, 56) for n, i in ids.items()}
        if any(v is None for v in raw0.values()): raise SystemExit("lectura de encoders incompleta; reintenta")
        q6 = to_model({**{n: float(v) for n, v in raw0.items()}}, cfg, cal); q0 = q6[:5].copy()
        p0, R0 = kin.fk(q0)
        def xy_of(lab):
            """centro (x,y m) de una casilla ('e4') o de una casilla de la zona de descarte ('D:L:3' izquierda / 'D:R:3' derecha, idx 0..14)"""
            if lab.startswith("D:"): _, sd, ix = lab.split(":"); return np.array(board.discard_slot("left" if sd.upper() == "L" else "right", int(ix))[:2])
            return np.array(board.square_center(lab)[:2])
        def map_comp(sq):
            if sq.startswith("D:"): return [0.0, 0.0]                                                      # fuera del tablero no hay mapa de compensacion
            mp = json.load(open(Path(__file__).resolve().parent.parent / "reports/phase5_handeye/comp_map.json")); P = np.array(mp["P"]); c = xy_of(sq) * 1000.0
            return (np.array([1.0, c[0] / 100, (c[1] - 150) / 100]) @ P).tolist()
        if a.comp_map:
            if not a.comp_src: a.comp_src = (np.array(map_comp(a.src)) + np.array(a.src_err)).tolist()          # sin parche: mapa + posicion real medida de la pieza
            if not a.comp_dst:
                a.comp_dst = map_comp(a.dst)
                if a.vs_pick or a.use_patches:                           # parches de destino medidos con el origen centrado por servo visual
                    ov = Path(a.parches) if a.parches else Path(__file__).resolve().parent.parent / "reports/phase5_handeye/comp_destino_vs.json"
                    if ov.exists() and a.dst in json.load(open(ov)): a.comp_dst = json.load(open(ov))[a.dst]; print(f"   (parche de destino {a.dst}: {a.comp_dst})")
            print(f"mapa de compensacion: origen {a.src} {np.round(a.comp_src,1)} mm | destino {a.dst} {np.round(a.comp_dst,1)} mm")
        cs = np.array(a.comp_src if a.comp_src else a.comp_mm) / 1000.0; cd = np.array(a.comp_dst if a.comp_dst else a.comp_mm) / 1000.0
        ajuste_fija = np.zeros(2)
        if a.vision_hibrida and (a.go or a.foto_fija is not None):
            inicio_fija = time.perf_counter()
            import cv2
            imagen_fija = cv2.imread(str(a.foto_fija)) if a.foto_fija else foto("fixed")[0]
            if imagen_fija is None:
                raise RuntimeError("No se pudo leer la foto fija de preagarre")
            if a.centrar_casilla:
                import ocupacion
                ocupacion.usar_referencia(a.vision_hibrida)
                ocupacion.validar_encuadre_imantado(imagen_fija)
                visible, _ = ocupacion.ocupacion_por_casilla(imagen_fija)
                if not visible.get(a.src):
                    raise RuntimeError(f"FIJA: no se confirma una pieza en {a.src}")
                if visible.get(a.dst):
                    raise RuntimeError(f"FIJA: el destino {a.dst} está ocupado")
                if a.ibvs_ficha:
                    color_ficha = color_ficha or visible[a.src]
                    fija = BaseFija(a.vision_hibrida, board)
                    centro_casilla_fija = fija.centro_casilla(a.src)
                    centro_medido = fija.medir_ficha(imagen_fija, a.src, color_ficha)
                    if centro_medido is None:
                        centro_medido = centro_casilla_fija
                        print(f"FIJA: {a.src} sin base confirmada; referencia de casilla")
                    else:
                        desplazamiento = centro_medido - centro_casilla_fija
                        # La fija adelanta el ajuste. La muñeca confirma el centrado final.
                        ajuste_fija = desplazamiento * (.002 / max(.002, np.linalg.norm(desplazamiento)))
                        print(f"FIJA: {a.src} base medida {np.round(centro_medido*1000, 2)} mm; "
                              f"ajuste de aproximación {np.round(ajuste_fija*1000, 2)} mm")
                    centro_ficha_fija = np.r_[centro_medido, board.top_z]
                print(f"FIJA: {a.src} ocupada, referencia XY calibrada {np.round(xy_of(a.src) * 1000, 2)} mm")
            else:
                fija = BaseFija(a.vision_hibrida, board)
                base_fija = fija.medir(imagen_fija, a.src)
                if base_fija is not None:
                    cs += base_fija
                    print(f"FIJA: base proyectada, ajuste de preagarre {np.round(base_fija * 1000, 2)} mm")
                else:
                    print("FIJA: base incierta; preagarre sobre el centro calibrado")
            print(f"FASE medición fija: {time.perf_counter() - inicio_fija:.2f} s", flush=True)
        inicio_plan = time.perf_counter()
        _cr = Path(__file__).resolve().parent.parent / "reports/calib_radial/correccion.json"               # correccion delante-atras por casilla (control/calib_radial.py), solo si esta ACTIVADA
        if a.comp_map and _cr.exists():
            _c = json.loads(_cr.read_text())
            if _c.get("activo"):
                _ys, _yd = _c["y_mm"].get(a.src, 0.0), _c["y_mm"].get(a.dst, 0.0); cs = cs + np.array([0.0, _ys / 1000.0]); cd = cd + np.array([0.0, _yd / 1000.0]); print(f"   correccion delante-atras: origen {_ys:+.1f} mm, destino {_yd:+.1f} mm")
        src_nominal = xy_of(a.src) + cs
        src, dst = src_nominal + ajuste_fija, xy_of(a.dst) + cd

        def altura_dedos_mm(q, apertura):
            return cp(q, apertura)[2] - board.top_z * 1000

        def comprobar_hover_ibvs(q, apertura, *, planificado=False):
            altura_dedos = altura_dedos_mm(q, apertura)
            if reticula is not None:
                minimo = altura_minima_preagarre(piece_h * 1000., planificado=planificado)
            else:
                minimo = max(40., piece_h * 1000. + 2.) if descenso_geometrico else 40.
            if altura_dedos < minimo:
                raise PreagarreBajo(f"Preagarre: dedos a {altura_dedos:.1f} mm sobre el tablero (mínimo {minimo:.1f} mm)")

        def preparar_ajuste_ibvs(tramo, q, apertura, *, tolerancia_m=.00025, comprobar=comprobar_hover_ibvs):
            for t in np.linspace(0, tramo.T, 12):
                p, _, z, x = tramo.sample(t)
                q, ik = kin.ik(p, z, x, q0=q, margin=.03, tol_pos_m=tolerancia_m)
                if not ik["ok"]:
                    raise RuntimeError(f"IBVS: {tramo.label} fuera de alcance")
                comprobar(q, apertura)
                q_to_raw(q, cfg, cal)
            tramo.comprobar_movimiento = comprobar
            return q

        def verificar_descenso(descenso, q):
            for t in np.linspace(0., descenso.T, 24):
                p, _, z, x = descenso.sample(t)
                q, ajuste = kin.ik(p, z, x, q0=q, margin=.03)
                if not ajuste["ok"] or cp(q, g_descenso)[2] - board.top_z * 1000 < 4.:
                    raise RuntimeError("Descenso fuera de alcance o demasiado bajo")
                q_to_raw(q, cfg, cal)

            def comprobar_altura_descenso(_, q_medido, __):
                altura_libre_mm = cp(q_medido, g_descenso)[2] - board.top_z * 1000
                if altura_libre_mm < 3.:
                    raise RuntimeError(f"Descenso: dedos a {altura_libre_mm:.2f} mm sobre el tablero (mínimo 3 mm)")

            descenso.update = comprobar_altura_descenso
            return q

        def preparar_ascenso_park(descenso, q_agarre):
            _, _, z0, x0 = descenso.sample(0.)
            _, _, z1, x1 = descenso.sample(descenso.T)
            if x1 @ x0 < 0:
                x0 = -x0
            ascenso = Segment(descenso.p1, descenso.p0, z1, z0, (x1, x0),
                              max(1., 1.875 * np.linalg.norm(descenso.p1 - descenso.p0) / .048),
                              label="ascenso con pieza")
            ascenso.sampled = ascenso.requiere_asentamiento = True
            p_agarre, R_agarre = kin.fk(q_agarre)
            centro_pieza = referenciar_pieza(p_agarre, R_agarre, board.top_z, piece_h)

            def regreso_con_captura(q_llegada):
                tramos = plan_regreso_directo(q_llegada, q_park_final, kin, cp, board.top_z, g_descenso, con_pieza=True)
                for tramo in tramos:
                    minimo = 0.1 if tramo.label == "girar con captura" else .015
                    for t in np.linspace(0., tramo.T, 31):
                        p, R = kin.fk(tramo.sample_q(t))
                        _, _, altura_base = geometria_pieza(p, R, centro_pieza, R_agarre, board.top_z, piece_h)
                        if altura_base < minimo:
                            raise RuntimeError("Captura: la pieza queda demasiado baja en la ruta a PARK")
                return tramos

            q = q_agarre
            for t in np.linspace(0., ascenso.T, 24):
                p, _, z, x = ascenso.sample(t)
                q, ajuste = kin.ik(p, z, x, q0=q, margin=.03)
                if not ajuste["ok"]:
                    raise RuntimeError("Captura: ascenso a PARK fuera de alcance")
                q_to_raw(q, cfg, cal)
            regreso_con_captura(q)
            ascenso.regreso_con_captura = regreso_con_captura
            return ascenso

        if a.transferir_ibvs_peon:
            p_local = np.r_[src, ref_p[2]]
            orientacion = transportar_orientacion(ref_p, p_local, ref_R)
            cambio_base = orientacion @ ref_R.T
            J_peon = J_peon @ cambio_base[:2, :2].T
            ref_p, ref_R = p_local, orientacion
            print(f"IBVS {a.src}: referencia transferida a la orientación local, Z {ref_p[2]*1000:.1f} mm", flush=True)
        if ref_peon is not None and np.linalg.norm(src - ref_p[:2]) > .004:
            raise RuntimeError("El centro geométrico queda fuera de la ventana del modelo IBVS")
        _safe = None
        if p0[2] < 0.095:                                                  # arranque desde una pose BAJA (p.ej. recien soltada una pieza en el descarte): primero subir a la forma de park con el mismo pan
            _safe = to_model({**json.load(open(Path(__file__).resolve().parents[2] / "configs/park_pose.json"))["raw"], "gripper": 3900}, cfg, cal)[1:4]
        factibilidad_plan = {}  # Solo esta planificacion; no reutiliza calibraciones ni poses anteriores.
        def planificar_extremos():
            alturas = [a.extra_hover_mm]
            if ref_peon is None and preagarre_reticula is None:
                alturas += [h for h in (28.0, 20.0, 12.0, 9.0, 6.0, 0.0, -6.0, -12.0, -20.0, -26.0)
                            if h != a.extra_hover_mm and (a.piece == "pawn" or h <= 20.0)
                            and (not verifica_preagarre or h >= 0.)]
            intentos = [(a.extra_hover_mm, a.separate_tilts, 0.08)]
            for mgn in (0.04, 0.02):
                for eh in alturas:
                    for st in (False, True):
                        intentos.append((eh, st, mgn))
            ultimo_err = None
            error_descenso_geometrico = None
            for eh, st, mgn in intentos:
                try:
                    segmentos, datos = plan_pick_place(
                        kin, board, cfg, src, None if a.soltar_en_park else dst, piece_h, p0, R0[:, 2], q0=q0, safe_q=_safe,
                        extra_h=eh / 1000.0, separate_tilts=st,
                        via_radius=(a.via_radius_mm / 1000.0 if a.via_radius_mm else None),
                        closing_mode=a.closing, z_grasp=(a.grasp_z_mm / 1000.0 if a.grasp_z_mm else None),
                        vertical_hover=a.vertical, place_dz=a.place_dz_mm / 1000.0,
                        preload=a.precarga_mm / 1000.0, liftoff_out=a.despegue_fuera_mm / 1000.0,
                        margin=mgn, feasibility_cache=factibilidad_plan,
                        src_tilt_deg=(inclinacion_preagarre if inclinacion_preagarre is not None
                                      else local_grasp.get("approach_tilt_deg") if local_grasp else None),
                    )
                    if verifica_preagarre:
                        hover = next(seg for seg in segmentos if seg.label == "a hover origen")
                        comprobar_hover_ibvs(hover.q1, g_open, planificado=True)
                        if descenso_geometrico:
                            try:
                                verificar_descenso(next(seg for seg in segmentos if seg.label == "descenso"), hover.q1)
                            except RuntimeError as exc:
                                error_descenso_geometrico = exc
                                raise
                    return segmentos, datos
                except RuntimeError as exc:
                    ultimo_err = exc
            raise error_descenso_geometrico or ultimo_err

        plan_en_curso = True
        try:
            S, info = planificar_extremos()
        except RuntimeError:
            if not np.any(ajuste_fija):
                raise
            print(f"FIJA: ajuste de aproximación de {a.src} fuera de alcance; uso el centro calibrado", flush=True)
            src = src_nominal.copy()
            S, info = planificar_extremos()
        if a.reanudar_agarre:
            agarre = next(s for s in S if s.label == "cerrar")
            if abs(p0[2] - agarre.p1[2]) > 0.008 or np.linalg.norm(p0[:2] - src) > 0.025:
                raise RuntimeError("reanudar: la pose actual no esta en el preagarre esperado")
            agarre.p0 = agarre.p1 = p0.copy()
            agarre.z0 = agarre.z1 = R0[:, 2].copy()
            agarre.x_des = R0[:, 0].copy()
            print("REANUDAR: agarre desde la pose fisica actual, sin repetir aproximacion")
        if a.arco_continuo and not a.soltar_en_park:
            # Cero simulación/MuJoCo: el arco continuo se construye solo con cinemática geométrica.
            S = con_arco(S, kin, None, dst, q0, a.max_rate * 0.85, ritmo_arco, q_agarre=q0 if a.reanudar_agarre else None, alto=piece_h, top_z=board.top_z, por_fases=por_fases)
        if a.optimizar:
            import opt_trayectoria as OT
            _qs, _ = kin.ik_multi([s for s in S if s.label == "cerrar"][0].p1, [s for s in S if s.label == "cerrar"][0].z1, None, q0=kin.q_ref, margin=0.02)
            S, oi = OT.optimizar_plan(kin, S, _qs)
            print(f"trayectoria OPTIMIZADA: {oi['T']:.1f} s | vel. articular max {oi['qd']:.2f} rad/s | radio min {oi['r_min']*1000:.0f} mm | altura min en transporte {oi['z_min_medio']*1000:.0f} mm | meseta alta {('%.0f mm' % (oi['z_mid']*1000)) if oi.get('z_mid') else 'no alcanzable'}")
        if a.salida_directa_park and not a.reanudar_agarre:
            hi = next(i for i, seg in enumerate(S) if seg.label == "a hover origen")
            park_referencia = None
            if (a.centrar_casilla and a.vision_hibrida) or a.regreso_directo_park:
                ruta_park = json.loads((HERE.parent / "reports/rutas/park_play_alto.json").read_text())
                raw_park = dict(zip(ruta_park["juntas"], ruta_park["raw"][0]))
                park_referencia = to_model({**raw_park, "gripper": raw0["gripper"]}, cfg, cal)[:5]
                if a.regreso_directo_park:
                    reposo = json.loads((HERE.parents[1] / "configs/park_pose.json").read_text())["raw"]
                    for junta in (ARM[1:] if a.soltar_en_park else ARM[1:4]):
                        raw_park[junta] = reposo[junta]
                    q_park_final = to_model({**raw_park, "gripper": raw0["gripper"]}, cfg, cal)[:5]
                    def verificar_regreso(retirada):
                        q_retirada, ajuste = kin.ik_multi(retirada.p1, retirada.z1, retirada.x_des,
                                                           q0=q_park_final, margin=.03, first_success=True)
                        if not ajuste["ok"]:
                            raise RuntimeError("Regreso directo: retirada fuera de alcance")
                        return plan_regreso_directo(q_retirada, q_park_final, kin, cp, board.top_z, g_rel)

                    if a.soltar_en_park:
                        descenso = next(seg for seg in S if seg.label == "descenso")
                        S[-1] = preparar_ascenso_park(descenso, verificar_descenso(descenso, S[hi].q1))
                        print("TRASLADO: ascenso vertical → PARK con pieza → suelta en PARK", flush=True)
                    else:
                        previsto = verificar_regreso(S[-1])
                        print(f"REGRESO DIRECTO: {' → '.join(tramo.label for tramo in previsto)}", flush=True)
            directos, info_directa = plan_directo(q0, S[hi].q1, kin, cp, board.top_z, g_open,
                                                  park_referencia=park_referencia, salida_rapida=a.centrar_casilla)
            S = directos + S[hi+1:]
            print(f"SALIDA DIRECTA: {info_directa['seconds']:.2f} s planificados | elevar antes de girar | altura minima de giro {info_directa['min_turn_height_mm']:.0f} mm")
        if verifica_preagarre:
            aproximacion = next(seg for seg in S if seg.label == "a hover origen")
            for t in np.linspace(0, aproximacion.T, 20):
                comprobar_hover_ibvs(aproximacion.sample_q(t), g_open, planificado=True)
            aproximacion.comprobar_movimiento = comprobar_hover_ibvs
            if usa_ibvs and ref_peon is None:
                ref_p, ref_R = kin.fk(aproximacion.q1)
            altura_hover = cp(aproximacion.q1, g_open)[2] - board.top_z * 1000
            print(f"FASE preagarre {a.src}: dedos a {altura_hover:.1f} mm sobre tablero", flush=True)
        plan_en_curso = False
        precisos = {id(s_) for k_, s_ in enumerate(S) if s_.label in ("descenso destino", ARCO) or (s_.label == "descenso" and k_ + 1 < len(S) and S[k_ + 1].label == "cerrar")}       # solo estas necesitan converger al milimetro
        if arco_agil:
            velocidad = min(0.45, a.max_rate * 0.85)
            for s_ in S:
                if isinstance(s_, JointSegment) and not isinstance(s_, DirectSegment):
                    minimo = 0.9 if s_.label == "a hover origen" else 0.45
                    duracion = max(minimo, 1.875 * np.max(np.abs(s_.q1 - s_.q0)) / velocidad)
                    s_.T = min(s_.T, duracion * a.speed)
        elif a.agil:
            for s_ in S:
                if s_.label in ("ascenso con pieza", "retirada") and not getattr(s_, "sampled", False): s_.T *= 0.67                    # ~1.5 veces mas rapido (queda por debajo de max_rate; la simulacion lo comprueba)
                elif s_.label == "descenso" and id(s_) not in precisos: s_.T *= 0.75
        labels = [s.label for s in S]
        ultima_etapa_plan = "ascenso con pieza" if a.soltar_en_park else a.until
        if a.from_label not in labels or ultima_etapa_plan not in labels:
            raise SystemExit(f"etapa ausente del plan. Etapas disponibles: {', '.join(labels)}")
        i0, i1 = labels.index(a.from_label), labels.index(ultima_etapa_plan)
        if a.from_label == LABELS[0] and (labels[0] in FREE_LABELS or a.salida_directa_park): i0 = 0                          # el giro alto previo forma parte de la 1a etapa
        print(f"apertura del gripper: {open_gap:.1f} mm entre pads (ancho de la pieza {PIECE_W[a.piece]} + {a.open_margin_mm:.0f} mm) -> g={g_open:.2f} rad, raw {g_to_raw(g_open)}  [maximo seria raw {OPEN_MIN}]")
        print(f"PLAN {a.src}->{a.dst} ({a.piece}, {piece_h*1000:.0f} mm): inclinacion {info['tilt_deg']:.0f} deg, z agarre {info['z_grasp']*1000:.1f} mm, hover {info['hover_h']*1000:.0f} mm | compensacion origen {a.comp_src or a.comp_mm} destino {a.comp_dst or a.comp_mm} mm")
        print(f"pose actual q(deg) {np.round(np.degrees(q0),1)}  TCP(mm) {np.round(p0*1000,1)}  gripper raw {raw0['gripper']}")
        if a.vision_hibrida:
            print(f"FASE cinemática para ejecutar: {time.perf_counter() - inicio_plan:.2f} s", flush=True)
        for lab in (a.from_label, a.until):
            if lab not in LABELS: raise SystemExit(f"etiqueta desconocida: {lab}")
        if i0 > i1: raise SystemExit("--from_label va despues de --until")
        print(f"\netapas a ejecutar: {labels[i0:i1+1]}")
        if not a.go: print("PLAN OK (sin verificación ni simulación). Anade --go para ejecutar estas etapas."); return
        from agarre_local import LocalIBVS, TemplateFeature, base_local, centrar as cerrar_centrado
        modelo_local = None
        if a.arco_continuo and a.centrado_final:
            color_local = a.centrar or a.alinear_color or "N"
            modelos_locales = json.loads(a.modelo_agarre_local.read_text()) if a.modelo_agarre_local.exists() else {}
            datos_locales = modelos_locales.get(f"{a.piece}_{color_local}")
            if datos_locales is not None:
                modelo_local = LocalIBVS(datos_locales, a.piece, color_local)
            elif not a.stop_before_close:
                raise RuntimeError("Falta calibracion local a altura de agarre; no muevo ni cierro. Usar camera_calib/calibrar_agarre_local.py desde preagarre centrado validado.")
        # ---- comprobaciones de arranque
        seg0 = S[i0]
        if isinstance(seg0, JointSegment):
            dev = np.degrees(np.abs(q0[:4] - kin.q_ref[:4]))
            qpk = to_model({**json.load(open(Path(__file__).resolve().parents[2] / "configs/park_pose.json"))["raw"], "gripper": 3900}, cfg, cal)[:4]; dpk = np.degrees(np.abs(q0[1:4] - qpk[1:4]))     # pose park (el pan es libre): el plan ya parte de la pose actual y esta simulado
            if np.any(dev > 25) and not np.all(dpk < 20) and not a.allow_any_start: raise SystemExit(f"la primera etapa parte de ready o de park: el brazo esta a {np.round(dev,0)} deg de ready. Ejecuta antes control/go_ready.py")
        else:
            if np.linalg.norm(p0 * 1000 - seg0.p0 * 1000) > 25 and not a.allow_any_start: raise SystemExit(f"el TCP esta a {np.linalg.norm(p0*1000 - seg0.p0*1000):.0f} mm del inicio de esta etapa: ejecuta las etapas en orden")
        for n, i in ids.items():
            if n != "gripper" and d.torque(i) != 0 and False: pass
        # ---- activar torque sin salto
        for n, i in ids.items():
            if n == "gripper": d.setup(i, GRIP_ACC, GRIP_SPEED, GRIP_TQ)
            else: d.setup(i, 20, 400, a.torque)
            d.goal(i, int(raw0[n]))
        if a.ganancias:                                                    # ganancias P/D/I solo durante la jugada (registro de bloqueo 55 a 1, sin tocarlo)
            for n, g in json.loads(Path(a.ganancias).read_text()).items():
                i = ids[n]
                if d.r1(i, 55) != 1: raise SystemExit(f"{n}: bloqueo distinto de 1: no escribo ganancias")
                for k_, reg in (("P", 21), ("D", 22), ("I", 23)):
                    v0 = d.r1(i, reg)
                    if v0 is None: raise SystemExit(f"{n}: ganancia ilegible")
                    gains_orig[(i, reg)] = v0
                    for _t in range(5):
                        d.w1(i, reg, g[k_]); time.sleep(0.02)
                        if d.r1(i, reg) == g[k_]: break
                    else: raise RuntimeError(f"no se pudo escribir {k_} en {n}")
            print(f"ganancias aplicadas: {a.ganancias}")
        def send_arm(rr_):
            if hasattr(d, "ph"):
                from scservo_sdk import GroupSyncWrite
                g_ = GroupSyncWrite(d.ph, d.pk, 42, 2)
                for nme in ARM: g_.addParam(ids[nme], [rr_[nme] & 0xFF, (rr_[nme] >> 8) & 0xFF])
                if g_.txPacket() == 0: return
            for nme in ARM: d.goal(ids[nme], rr_[nme])
        for n, i in ids.items(): d.torque_on(i)
        hold = True
        ctrl = ClosedLoopController(kin, cfg); ctrl.reset(q0); q_prev = q0.copy()
        log = open(HERE / "reports/phase2/pick_place_real.csv", "a", newline=""); w = csv.writer(log)
        tick_f = open(HERE / "reports/phase2/pick_place_ticks.csv", "a", newline=""); tick_w = csv.writer(tick_f)     # cada ciclo: t, etapa, recortado, q_meas(5), q_pedido(5), q_enviado(5)
        def read_state():
            r = {n: d.r2(i, 56) for n, i in ids.items()}
            return None if any(v is None for v in r.values()) else r
        def confirm(read, limit, i):
            v = read(i)
            if v is None or v <= limit: return v
            for _ in range(3):
                time.sleep(0.02); x = read(i)
                if x is None or x <= limit: return x
            return v
        ultima_lectura_termica = -float("inf")
        def guard():
            nonlocal ultima_lectura_termica
            ahora = time.monotonic()
            medir_temperatura = ahora - ultima_lectura_termica >= .75
            for n, i in ids.items():
                limite = a.max_current_mA if n != "gripper" else 450
                cur = confirm(d.current_mA, limite, i)
                if cur is not None and cur > limite:
                    raise RuntimeError(f"sobrecorriente {n}: {cur:.0f} mA (confirmada)")
                if medir_temperatura:
                    t = confirm(d.temp, a.max_temp, i)
                    if t is not None and t > a.max_temp:
                        raise RuntimeError(f"temperatura {n}: {t} C (confirmada)")
            if medir_temperatura:
                ultima_lectura_termica = ahora
        def move_gripper(g_rad, label):
            target = g_to_raw(g_rad); closing = (label == "cerrar")
            if closing: target = min(target, soft_raw)               # agarre suave: no se manda al limite 3900, se cierra hasta SOFT_RAW (o hasta el contacto, lo que ocurra antes)
            if not closing:
                actual = d.r2(ids["gripper"], 56)
                if actual is not None and abs(actual-target) < 15:
                    confirmada = d.r2(ids["gripper"], 56)
                    if confirmada is not None and abs(confirmada-target) < 15:
                        return confirmada, target  # Ya abierta: no repetir orden ni espera.
            lento = closing or (a.arco_continuo and label == "soltar")
            velocidad = GRIP_SPEED_CLOSE if lento else GRIP_SPEED
            if arco_agil and lento:
                velocidad = (270 if closing else 310) if a.vision_hibrida else (225 if closing else 260)
            d.setup(ids["gripper"], GRIP_ACC, velocidad, GRIP_TQ_CLOSE if closing else GRIP_TQ)
            p_start = d.r2(ids["gripper"], 56)
            if p_start is None:
                raise RuntimeError("Pinza: no leo la posicion inicial; no cierro")
            contacto_confirmado = False
            d.goal(ids["gripper"], target); t0 = time.time(); last = None; still = 0
            # El recorrido desde aperturas grandes tarda más y el contacto exige
            # varias lecturas estables al final del cierre con par limitado.
            timeout_gripper = max(8., min(15., 1.4 * abs(target - p_start) / velocidad + 1.)) if closing else 8.
            while time.time() - t0 < timeout_gripper:
                guard(); pos = d.r2(ids["gripper"], 56)
                if pos is None: continue
                if abs(pos - target) < 15: break
                still = still + 1 if (last is not None and abs(pos - last) < 2 and abs(pos - p_start) > 40) else 0       # el contacto solo cuenta si ya se movio
                if still >= 8:                                        # exige contacto mantenido antes de levantar
                    contacto_confirmado = closing
                    if closing: d.goal(ids["gripper"], int(pos + PRELOAD)); print(f"   contacto en raw {pos}: sujecion suave (objetivo {int(pos + PRELOAD)}, par {GRIP_TQ_CLOSE})")
                    break
                last = pos; time.sleep(0.08)
            time.sleep(0.15 if arco_agil else 0.3)
            final = d.r2(ids["gripper"], 56)
            if closing:
                confirmar_cierre(p_start, final, target, contacto_confirmado)
            elif final is None or abs(final-target)>20:
                raise RuntimeError("Pinza: apertura no confirmada; no continuo")
            return final, target
        JD = ("descenso", "descenso destino", "ascenso con pieza", "retirada")
        hold_ref = [None, None]; held_off = [0.0]
        servo_fast = [False]; _lim0 = (ctrl.vmax, ctrl.dqmax)
        def set_fast(flag):
            """modo RAPIDO (aproximacion y transporte): sube el registro de velocidad de los servos del brazo y los limites del controlador; en las etapas de precision vuelve a 400 pasos/s (~0.6 rad/s)"""
            transito_directo = a.salida_directa_park and flag
            for n_ in ARM: d.w1(ids[n_], 41, max(a.fast_acc, 150) if transito_directo else (a.fast_acc if flag else 20)); d.w2(ids[n_], 46, 3000 if transito_directo else (a.fast_servo if flag else 400))                              # aceleracion (reg. 41) y velocidad (reg. 46): con aceleracion 20 el servo tardaria ~1 s en alcanzar la velocidad y el lazo se desbocaba
            ctrl.vmax, ctrl.dqmax = (_lim0[0] * a.fast_scale, _lim0[1] * a.fast_scale) if flag else _lim0; servo_fast[0] = flag
        def run_ticks(seg):
            nonlocal q_prev
            comprobar_movimiento = getattr(seg, "comprobar_movimiento", None)
            actualizar = getattr(seg, "update", None)
            directo = isinstance(seg, DirectSegment)
            afinar_altura = directo and seg.label in ("a hover origen", "retirada corta para PARK")
            fast_now = seg.high if directo else ((not a.no_fast) and (seg.label in FAST_LABELS or bool(a.giro_speed and seg.label in FREE_LABELS)))
            if fast_now != servo_fast[0]: set_fast(fast_now)
            jm = (a.joint_descent_r_mm > 0 and seg.label in JD and not isinstance(seg, (JointSegment, ArcSegment)) and max(np.hypot(*seg.p0[:2]), np.hypot(*seg.p1[:2])) * 1000 > a.joint_descent_r_mm)
            if jm:                                                     # lejos de la base: interpolacion articular desde la pose actual hasta la IK exacta del final, y refinado con los encoders
                st_ = read_state(); qm_ = to_model({**{n: float(v) for n, v in st_.items()}}, cfg, cal)[:5]; xd_ = seg.x_des[0] if isinstance(seg.x_des, tuple) else seg.x_des
                for mg_, xx_ in ((0.05, xd_), (0.02, xd_), (0.02, None), (0.0, None)):          # si el desplazamiento del servo pone el punto en el borde del espacio de trabajo: relajar margen y, si hace falta, el giro alrededor del eje de la herramienta
                    q1j, inf1 = kin.ik_multi(seg.p1, seg.z1, xx_, q0=qm_, tries=8, margin=mg_)
                    if inf1["ok"] or (xx_ is not None and inf1["pos_err_m"] < 0.0015 and inf1["ang_err_rad"] < np.radians(1.0)): inf1["ok"] = True; break     # IK casi convergida CON eje de cierre (<1.5 mm, <1 deg): vale; soltar el eje dejaba el roll en 20 deg (pads en diagonal)
                if not inf1["ok"]: raise RuntimeError(f"sin IK para el final de '{seg.label}' (descenso articular)")
                if (mg_, xx_) != (0.05, xd_): print(f"   (IK de '{seg.label}': margen {mg_}, eje de cierre {'libre' if xx_ is None else 'fijo'})")
                q_prev = qm_.copy(); ctrl.reset(qm_); seg = JointSegment(qm_, q1j, seg.T, gripper=seg.gripper, label=seg.label)
            espera_agarre = arco_agil and seg.label == "descenso"
            espera_pose = not directo and (espera_agarre or (arco_agil and seg.label == "a hover origen"))
            espera_visual = seg.label in ("IBVS", "PBVS")
            q_estable = None
            quietos_ = []; t0_seg = time.time(); t_prev = t0_seg; k = -1; done = False; settle_dl = None; err_last = None; lead_bad = 0                       # el tiempo de la trayectoria sigue el RELOJ real (no el numero de ciclos)
            exige_pose = getattr(seg, "requiere_asentamiento", False)
            reloj_arco = TrackingClock(seg.T, np.radians(a.lead_stop_deg)) if seg.label == ARCO or directo or exige_pose else None
            saturado_anterior = False
            lead_enviado_anterior = 0.0
            while not done:
                k += 1; now = time.time(); sp = 1.0 if seg.label == 'realineacion' else ((a.transport_speed or a.speed) if seg.label == 'transporte' else (a.approach_speed if (fast_now and seg.label == 'a hover origen') else a.speed)); sp = 1.0 if getattr(seg, 'sampled', False) else (a.giro_speed if (fast_now and seg.label in FREE_LABELS) else sp); t = (now - t0_seg) * sp; dt_act = float(np.clip(now - t_prev, 0.005, 0.12)); t_prev = now
                t_directo_anterior = reloj_arco.t if directo else None
                if reloj_arco is not None:
                    if now - t0_seg > 3 * seg.T + 5.0:
                        raise RuntimeError(f"{seg.label}: tiempo maximo de seguimiento agotado ({3 * seg.T + 5.0:.1f} s); escala {reloj_arco.scale:.2f}")
                    t, sp = reloj_arco.advance(dt_act, lead_enviado_anterior, saturado_anterior)
                if getattr(seg, 'finished', None) is not None and seg.finished(): t = seg.T            # servo visual continuo: termina al converger
                if t >= seg.T:                                         # fin de la trayectoria: seguir corrigiendo hasta converger (o hasta el limite de tiempo)
                    t = seg.T
                    if settle_dl is None:
                        espera = a.settle_s if (not a.agil or id(seg) in precisos or seg.label == ARCO) else (0.5 if seg.label == "ascenso con pieza" else 0.25)
                        if arco_agil and seg.label == "centrado origen":
                            espera = 0.55
                        settle_dl = now + ((4.0 if afinar_altura else 2.0) if directo else (max(1.0, a.settle_s) if espera_pose else espera))
                    if directo:
                        if now > settle_dl:
                            raise RuntimeError(f"Salida directa: no se confirmo el final de {seg.label}; no avanzo a la siguiente fase")
                    elif espera_pose:
                        if now > settle_dl:
                            q_estable = q_meas.copy() if q_estable is None else q_estable
                            done = True
                    elif exige_pose:
                        if now > settle_dl:
                            raise RuntimeError(f"{seg.label}: no se confirmó el punto final; no se inicia la fase siguiente")
                    elif (err_last is not None and err_last < a.settle_tol_mm) or now > settle_dl:
                        done = True
                st = read_state()
                if st is None: time.sleep(dt); continue
                q6_medida = to_model(st, cfg, cal)
                q_meas = q6_medida[:5]
                if comprobar_movimiento is not None:
                    comprobar_movimiento(q_meas, q6_medida[5])
                if isinstance(seg, JointSegment) and actualizar is not None:
                    actualizar(now, q_meas, dt_act)
                if directo and limitar_referencia(seg, reloj_arco, q_meas, t_directo_anterior):
                    t = reloj_arco.t
                    if t < seg.T:
                        settle_dl = None
                if directo and t >= seg.T:
                    quietos_.append((now, q_meas.copy()))
                    quietos_[:] = [item for item in quietos_ if now-item[0] <= .20]
                    done = fase_confirmada(seg, q_meas, cp, board.top_z, quietos_, apertura=q6_medida[5])
                if espera_visual and t >= seg.T:
                    quietos_.append((now, q_meas.copy()))
                    quietos_[:] = [item for item in quietos_ if now-item[0] <= .16]
                    if pose_estable(quietos_):
                        done = True
                if espera_pose and not done:
                    quietos_.append((now, q_meas.copy()))
                    while len(quietos_) > 1 and now - quietos_[1][0] >= 0.25:
                        quietos_.pop(0)
                    if t >= seg.T and now - quietos_[0][0] >= 0.25 and np.degrees(np.ptp([q for _, q in quietos_], axis=0)).max() <= 0.15:
                        q_estable = q_meas.copy()
                        done = True
                elif not directo and a.centrado_rapido and a.centrar and seg.label == "a hover origen" and t >= seg.T:         # quieto = ninguna junta se movio mas de 0.15 deg en los ultimos 0.25 s
                    quietos_.append((now, q_meas.copy())); quietos_[:] = [x for x in quietos_ if now - x[0] <= 0.35]
                    if now - quietos_[0][0] >= 0.25 and np.degrees(np.ptp([x[1] for x in quietos_], axis=0)).max() < 0.15: done = True
                if afinar_altura and t >= seg.T:
                    # Corregir deflexion de gravedad al llegar; no aceptar una
                    # postura estable que quede por debajo de la altura prevista.
                    p_final, R_final = kin.fk(seg.q1)
                    err_last = float(np.linalg.norm(kin.fk(q_meas)[0]-p_final)*1000)
                    qc, _ = ctrl.step(q_meas, p_final, np.zeros(3), R_final[:, 2], R_final[:, 0], dt_act)
                elif isinstance(seg, JointSegment):
                    qc = seg.sample_q(t); ctrl.q_cmd = qc.copy()
                    err_last = float(np.max(np.abs(q_meas - seg.q1))) * 150.0
                else:
                    p_medida, R_medida = kin.fk(q_meas)
                    err_last = float(np.linalg.norm(p_medida - seg.p1) * 1000)
                    if exige_pose and t >= seg.T:
                        quietos_.append((now, q_meas.copy()))
                        quietos_[:] = [item for item in quietos_ if now - item[0] <= .20]
                        _, _, z_final, x_final = seg.sample(seg.T)
                        coseno = np.cos(np.radians(3.))
                        done = (err_last <= 2.0 and R_medida[:, 2] @ z_final >= coseno
                                and abs(R_medida[:, 0] @ x_final) >= coseno
                                and pose_estable(quietos_, min_span=.10, tolerance_deg=.15))
                    if actualizar is not None:
                        actualizar(now, q_meas, dt_act)
                    p_ref, v_ref, z_ref, x_ref = seg.sample(t); qc, _ = ctrl.step(q_meas, p_ref, v_ref * sp, z_ref, x_ref, dt_act)
                if espera_agarre and done:
                    # Mantiene la pose confirmada mientras se mueve la pinza.
                    qc = q_estable
                    ctrl.reset(q_estable)
                if not isinstance(seg, JointSegment) or directo:         # guarda del lazo: la orden no puede alejarse de la medida
                    lead = float(np.degrees(np.max(np.abs(qc - q_meas)))); lead_bad = lead_bad + 1 if lead > a.lead_stop_deg else 0
                    if lead_bad >= 3:
                        j = int(np.argmax(np.abs(qc - q_meas)))
                        enviado = float(np.degrees(q_prev[j] - q_meas[j]))
                        escala = reloj_arco.scale if reloj_arco is not None else 1.0
                        raise RuntimeError(f"lazo desbocado en '{seg.label}': orden a {lead:.1f} deg de la medida durante 3 ciclos (limite {a.lead_stop_deg} deg); {ARM[j]}: medida {np.degrees(q_meas[j]):.1f}, calculada {np.degrees(qc[j]):.1f}, ultima enviada {np.degrees(q_prev[j]):.1f} deg, diferencia enviada {enviado:+.1f} deg, escala {escala:.2f}")
                qpre = qc.copy()
                q_old = q_prev.copy()
                clipped = False
                if espera_agarre and done:
                    # El objetivo es la posición física actual. Limitarlo desde la
                    # última orden dejaría un objetivo residual durante el cierre.
                    q_old = qc
                else:
                    rate = seg.max_rate if directo and fast_now else (a.fast_rate if fast_now else a.max_rate)
                    lim = min(rate * dt_act, .16 if directo and rate > 3.2 else .12 if directo else .10)
                    clipped = bool(np.any(np.abs(qc - q_prev) > lim))
                    qc = q_prev + np.clip(qc - q_prev, -lim, lim)
                    qc = np.clip(qc, kin.lo + 0.03, kin.hi - 0.03)
                    qc[4] = np.clip(qc[4], -1.2, 1.2)
                saturado_anterior = clipped or bool(np.any(np.abs(qc - qpre) > 1e-9))
                lead_enviado_anterior = float(np.max(np.abs(qc - q_meas)))
                if comprobar_movimiento is not None:
                    comprobar_movimiento(qc, q6_medida[5])
                q_prev = qc.copy()
                # Validar TODO el lote antes de enviar la primera suborden.
                lote = [q_to_raw(q_old + (qc-q_old)*(s_/a.interp), cfg, cal) for s_ in range(1,a.interp+1)]
                for s_, raw_cmd in enumerate(lote,1):
                    send_arm(raw_cmd)
                    if s_ < a.interp: time.sleep(max(0.0, dt * s_ / a.interp - (time.time() - now)))
                ctrl.accept_sent(qc)  # No acumular la parte rechazada por los limites de envio.
                tick_w.writerow([round(time.time(), 3), seg.label, int(clipped), *np.round(q_meas, 4), *np.round(qpre, 4), *np.round(qc, 4)]); tick_f.flush()
                if k % 3 == 0: guard()                                   # la guarda lee 12 registros por servo: cada 3 ciclos para no frenar el lazo
                if k % 3 == 0:
                    tcp = kin.fk(q_meas)[0] * 1000; live_status.publish(f"{a.src}->{a.dst}", tcp - comp3 * 1000, (seg.sample(t)[0] - comp3) * 1000 if not isinstance(seg, JointSegment) else None, seg.label, None)
                    w.writerow([round(time.time(), 2), seg.label, *np.round(q_meas, 4), *np.round(tcp, 1), st["gripper"]]); log.flush()
                if q_estable is None:
                    time.sleep(max(0.0, dt - (time.time() - now)))             # dormir solo lo que falta para completar el periodo
            if not a.arco_continuo and (jm or (isinstance(seg, JointSegment) and seg.label in ("a hover origen", "realineacion"))):          # el hover por articulaciones queda ~10 mm bajo lo planeado por la gravedad: refinar con los encoders hasta la pose exacta (los pads quedan por ENCIMA del peon)
                tr = q_to_raw(seg.q1, cfg, cal)
                if seg.label not in ("ascenso con pieza", "retirada"):                                    # tras subir o retirarse no hace falta precision de milimetros: se ahorra el refinado (~3 s cada uno)
                    refine(d, {n: ids[n] for n in ARM}, tr, tol=(4 if seg.label == "descenso destino" else 3), max_iter=(4 if seg.label == "descenso destino" else 8), max_current_mA=a.max_current_mA, verbose=False) if not a.agil else refine(d, {n: ids[n] for n in ARM}, tr, tol=4, max_iter=4, settle=0.25, max_current_mA=a.max_current_mA, verbose=False)
                q_prev = seg.q1.copy(); ctrl.reset(seg.q1)
            return q_estable

        geo_vs = HC.Geo(kin); vs_done = [False]
        vs_last = [0.0]; vs_vlast = [None]; grasp_ref = [None]; vs_hover_shift = np.zeros(2)
        def vs_center_discreto(require_band=False):
            """servo visual de centrado lateral (camara de muneca): mide, corrige con segmentos cortos y devuelve el desplazamiento total aplicado al TCP (mm, mundo)"""
            nonlocal q_prev
            scale = (VS.U_R - VS.U_L) / open_gap * 1.08; prev = None; p_first = None; p_m = None
            for it in range(a.vs_iters + 1):
                time.sleep(0.5); st_ = read_state(); q_m = to_model({**{n: float(v) for n, v in st_.items()}}, cfg, cal)[:5]; p_m, R_m = kin.fk(q_m)
                if p_first is None: p_first = p_m.copy()
                for try_ in range(5):                                                       # un fotograma puede salir borroso o con la exposicion aun ajustandose tras mover el brazo: hasta 5 intentos
                    img_ = HC.grab_wrist(); det = VS.detect_white(img_, save=str(Path(__file__).resolve().parent.parent / "reports/phase5_handeye/vs_pick_ultima.jpg"))
                    if det is None: det = VB.centroid(img_)                                    # respaldo con la silueta completa (hover y altura de agarre)
                    if det is not None: break
                    time.sleep(0.4)
                if det is None: raise RuntimeError("VS: no veo la pieza blanca entre los pads tras 5 intentos: paro antes de bajar/cerrar (imagen en reports/phase5_handeye/vs_pick_ultima.jpg)")
                cent_mm = (det["u"] - (VS.U_L + VS.U_R) / 2) / scale                       # centroide (sesgado por la cabeza): solo informativo/respaldo
                bm = VB.measure_auto(img_); VB.overlay(img_, bm, str(Path(__file__).resolve().parent.parent / "reports/phase5_handeye/vs_band_ultima.jpg"))      # BANDA del collar entre los dos pads: simetria real de los huecos
                if bm is None:
                    if require_band: raise RuntimeError("VS: no puedo medir la banda peon/pads a altura de agarre: paro antes de cerrar (imagen en reports/phase5_handeye/vs_pick_ultima.jpg)")
                    err_mm, src_ = cent_mm, "centroide"
                else: err_mm, src_ = bm["off_px"] / scale, "banda"
                vs_last[0] = err_mm; print(f"   VS iter {it}: error lateral {err_mm:+.1f} mm [{src_}; centroide {cent_mm:+.1f} mm; pieza en u = {det['u']:.0f} px]")
                if abs(err_mm) < a.vs_tol_mm: print("   VS: centrado"); break
                if it == a.vs_iters: print("   VS: iteraciones agotadas"); break
                if prev is not None and abs(err_mm) > 1.3 * abs(prev): print("   VS: el error crece: paro la correccion"); break
                prev = err_mm; Rg_, tg_ = geo_vs.gripper(q_m); Rx_, tx_ = geo_vs.nominal_cam2gripper(); xr = (Rg_ @ Rx_)[:, 0]; xh = np.array([xr[0], xr[1], 0.0]); xh /= np.linalg.norm(xh)
                step = float(np.clip(a.vs_gain * err_mm, -a.vs_max_step_mm, a.vs_max_step_mm)) / 1000.0; tgt = p_m + xh * step
                seg_v = Segment(p_m, tgt, R_m[:, 2], R_m[:, 2], R_m[:, 0], 1.5, label="vs"); q_prev = q_m.copy(); ctrl.reset(q_m); run_ticks(seg_v)
            return (p_m - p_first) * 1000.0 if p_first is not None else np.zeros(3)


        def vs_center(require_band=False):
            """SERVO VISUAL CONTINUO con filtro de KALMAN (camara de muneca). Un hilo mide (banda peon-pads con confianza; centroide solo de respaldo en el hover) a ~12 Hz.
            Estado: error lateral e (mm) del peon respecto al centro de los pads. PREDICCION con el movimiento REAL medido por los encoders (no el ordenado, asi la zona muerta/caida no engana);
            ACTUALIZACION con cada imagen ALINEADA EN EL TIEMPO (se le resta lo que el brazo se movio desde el instante de la imagen), ruido segun la confianza y PUERTA de innovacion (3 sigma:
            los saltos se rechazan; 5 seguidos = medida perdida). Ley proporcional sobre la estimacion, limitada en velocidad (mas suave a altura de agarre). Aborta si diverge o no converge."""
            if a.vs_discrete: return vs_center_discreto(require_band)
            import threading
            from collections import deque
            nonlocal q_prev
            scale = (VS.U_R - VS.U_L) / open_gap * 1.08; st_ = read_state(); q_m = to_model({**{n: float(v) for n, v in st_.items()}}, cfg, cal)[:5]; p_m, R_m = kin.fk(q_m)
            Rg0, tg0 = geo_vs.gripper(q_m); Rx0, tx0 = geo_vs.nominal_cam2gripper(); xr0 = (Rg0 @ Rx0)[:, 0]; xh = np.array([xr0[0], xr0[1], 0.0]); xh /= np.linalg.norm(xh)           # derecha de la imagen en el mundo (fija durante este servo)
            dh = max(0.0, (float(p_m[2]) * 1000.0 - (a.grasp_z_mm - 2.0)) / max(float(R_m[2, 2] * -1.0), 0.5)); d0 = a.vs_d0_mm                      # altura del TCP sobre la de agarre, medida a lo largo del eje de la herramienta
            scale = scale * d0 / (d0 + dh)                                                                        # la camara va pegada a los pads: al subir, el peon se aleja y los px/mm CAEN (11.1 a altura de agarre, ~2.7 con el TCP 53 mm mas arriba; medido en el servo)
            print(f"   VS: altura sobre el agarre {dh:.0f} mm -> escala {scale:.1f} px/mm")
            yr0 = (Rg0 @ Rx0)[:, 1]; yh = np.array([yr0[0], yr0[1], 0.0]); yh /= (np.linalg.norm(yh) + 1e-9)                    # abajo de la imagen en el mundo (eje de PROFUNDIDAD: a lo largo de los pads); mover la camara hacia abajo sube el peon en la imagen
            try: vref = json.load(open(Path(__file__).resolve().parent.parent / "reports/phase5_handeye/comp_destino_vs.json")).get("v_ref", {}).get(a.src)             # referencia de PROFUNDIDAD de esta casilla (fila del peon en un agarre que funciono); sin ella no se servoea la profundidad
            except Exception: vref = None
            print(f"   VS: referencia de profundidad de {a.src}: {'ninguna aun (profundidad solo medida)' if vref is None else f'v = {vref:.0f} px'}")
            tip_z = float(p_m[2]) * 1000.0 - 18.0; top_z = (board.top_z + piece_h) * 1000.0                                  # punta de los pads ~18 mm bajo el TCP; tope del peon
            lim_mm = a.vs_max_total_mm if tip_z >= top_z + 8.0 else min(a.vs_max_total_mm, 6.0, max(1.5, (open_gap - PIECE_W[a.piece]) / 2.0 - 1.5))                         # con los pads A LA ALTURA del peon solo se permite corregir 6 mm (huelgo de 8 mm por lado): mas arriba lo tumbaria
            print(f"   VS: punta de los pads a {tip_z:.0f} mm (tope del peon {top_z:.0f} mm) -> correccion maxima {lim_mm:.0f} mm")
            seg = VSSegment(p_m, R_m[:, 2], R_m[:, 0], a.vs_timeout_s * a.speed, label="vs"); latest = [None]; stop = [False]; nfr = [0]; ovl = str(Path(__file__).resolve().parent.parent / "reports/phase5_handeye/vs_band_ultima.jpg")
            def worker():
                while not stop[0]:
                    try:
                        img_ = HC._fetch("wrist", 1)
                        if img_ is None: img_ = HC.grab_wrist()
                        t_img = time.time() - 0.04; det = VB.centroid(img_); bm = VB.measure_auto(img_); nfr[0] += 1                                    # t_img: instante aprox. de la captura (latencia de transporte ~40 ms)
                        if nfr[0] % 3 == 0: VB.overlay(img_, bm, ovl)
                        cm = (det["u"] - (VS.U_L + VS.U_R) / 2) / scale if det else float("nan"); zv = ((det["v"] - vref) / (scale * 0.9)) if (det and require_band and vref is not None) else None; vraw = det["v"] if det else None                                    # error de profundidad (mm): fila del peon respecto a la de referencia (escala vertical algo menor por la inclinacion)
                        if bm is not None: latest[0] = dict(t=t_img, z=bm["off_px"] / scale, sig=0.7 + 3.0 * (1.0 - bm["conf"]), conf=bm["conf"], src="banda", cent=cm, zv=zv, vraw=vraw)
                        elif det is not None and not require_band: latest[0] = dict(t=t_img, z=cm, sig=3.0, conf=0.3, src="centroide", cent=cm)
                        else: latest[0] = dict(t=t_img, z=None, sig=None, conf=0.0, src="sin medida", cent=cm)
                    except Exception as e: latest[0] = dict(t=time.time(), z=None, sig=None, conf=0.0, src=f"error {e}", cent=float("nan"))
            zs_ = []; kf = dict(x=None, P=None, last_t=0.0, rej=0, lost_since=None, ok_since=None, e0=None, t0=time.time(), s_prev=None, n_upd=0, n_rej=0); hist_s = deque(maxlen=120); done = [False]; log_ = []
            def s_at(t):                                                                # coordenada lateral del brazo en el instante t (interpolada del historial de encoders)
                if not hist_s: return 0.0
                if t <= hist_s[0][0]: return hist_s[0][1]
                for (t1, s1), (t2, s2) in zip(list(hist_s)[:-1], list(hist_s)[1:]):
                    if t1 <= t <= t2: return s1 + (s2 - s1) * (t - t1) / max(t2 - t1, 1e-6)
                return hist_s[-1][1]
            def update(now, q_meas, dt):
                s_now = float(kin.fk(q_meas)[0] @ xh); hist_s.append((now, s_now))
                if kf["s_prev"] is not None and kf["x"] is not None: kf["x"] -= (s_now - kf["s_prev"]) * 1000.0; kf["P"] += 0.5 * dt          # prediccion con el movimiento medido; Q = 0.5 mm^2/s
                kf["s_prev"] = s_now; m = latest[0]
                if m is not None and m["z"] is not None and m["t"] != kf["last_t"] and now - m["t"] < 0.6:
                    kf["last_t"] = m["t"]; z_now = m["z"] - (s_now - s_at(m["t"])) * 1000.0; R = m["sig"] ** 2           # medida alineada en el tiempo
                    if kf["x"] is None: kf["x"], kf["P"] = z_now, R; kf["n_upd"] += 1
                    else:
                        y = z_now - kf["x"]; S = kf["P"] + R
                        zs_.append(z_now); zs_[:] = zs_[-4:]
                        if y * y > 9.0 * S:                                                                        # puerta de innovacion: salto inverosimil
                            kf["rej"] += 1; kf["n_rej"] += 1
                            if kf["rej"] >= 4 and len(zs_) >= 4 and (max(zs_) - min(zs_)) < 3.0: kf["x"], kf["P"], kf["rej"] = float(np.median(zs_)), R, 0           # las medidas nuevas concuerdan entre si: el ESTADO era el equivocado, se reinicializa
                        else: K = kf["P"] / S; kf["x"] += K * y; kf["P"] *= (1 - K); kf["rej"] = 0; kf["n_upd"] += 1
                    log_.append((now, m["z"], kf["x"], m["src"], m["cent"], m["conf"]))
                valid = kf["x"] is not None and m is not None and m["z"] is not None and now - m["t"] < 0.6 and kf["rej"] < 5
                if not valid:
                    kf["lost_since"] = kf["lost_since"] or now; seg.v[:] = 0.0
                    if now - kf["lost_since"] > 2.0: raise RuntimeError(f"VS continuo: medida perdida o inconsistente durante 2 s ({m['src'] if m else 'sin imagen'}, rechazos {kf['rej']}): paro")
                    return
                kf["lost_since"] = None; ef = kf["x"]
                if kf["e0"] is None: kf["e0"] = ef
                if now - kf["t0"] > 1.5 and abs(ef) > abs(kf["e0"]) + 4.0: raise RuntimeError(f"VS continuo DIVERGE: error estimado {ef:+.1f} mm (inicial {kf['e0']:+.1f}); paro para no empujar la pieza")
                kk, vm = (a.vs_k * 0.6, a.vs_vmax_mm_s * 0.4) if require_band else (a.vs_k, a.vs_vmax_mm_s)
                ev_ok = True
                if m.get("vraw") is not None: kf["vl"] = m["vraw"]
                if require_band and m.get("zv") is not None:                                                              # PROFUNDIDAD: EMA de la fila del peon y paso a lo largo de yh (hacia abajo de la imagen si el peon esta demasiado abajo)
                    kf["ev"] = m["zv"] if kf.get("ev") is None else 0.6 * kf["ev"] + 0.4 * m["zv"] if m["t"] != kf.get("ev_t") else kf["ev"]; kf["ev_t"] = m["t"]
                    ev = kf["ev"]; vv = 0.0 if abs(ev) < 0.4 else float(np.clip(kk * ev, -vm, vm)); stp = yh * vv / 1000.0 * dt
                    if abs(float((seg.p + stp - seg.p0) @ yh)) * 1000 <= a.vs_depth_max_mm: seg.p += stp; seg.v = seg.v + yh * vv / 1000.0
                    ev_ok = abs(ev) < max(a.vs_tol_mm, 1.5)
                vcmd = 0.0 if abs(ef) < 0.3 else float(np.clip(kk * ef, -vm, vm)); step = xh * vcmd / 1000.0 * dt
                if np.linalg.norm(seg.p + step - seg.p0) * 1000 <= lim_mm: seg.p += step; seg.v = xh * vcmd / 1000.0
                else: seg.v[:] = 0.0
                if abs(ef) < max(a.vs_tol_mm, 1.0) and kf["P"] < 1.0 and ev_ok:
                    kf["ok_since"] = kf["ok_since"] or now
                    if now - kf["ok_since"] >= 0.4: done[0] = True
                else: kf["ok_since"] = None
            seg.update = update; seg.finished = lambda: done[0]
            th = threading.Thread(target=worker, daemon=True); th.start(); t_a = time.time()
            try:
                q_prev = q_m.copy(); ctrl.reset(q_m); run_ticks(seg)
            finally: stop[0] = True; th.join(timeout=2.0)
            ef = kf["x"] if kf["x"] is not None else float("nan"); e0 = log_[0][1] if log_ else float("nan"); src_ = log_[-1][3] if log_ else "?"; sg = float(np.sqrt(kf["P"])) if kf["P"] is not None else float("nan")
            print(f"   VS continuo+Kalman [{src_}]: error {e0:+.1f} -> {ef:+.1f} mm (+-{sg:.1f}) en {time.time()-t_a:.1f} s | {kf['n_upd']} medidas usadas, {kf['n_rej']} rechazadas | {'convergio' if done[0] else 'TIEMPO AGOTADO'}; centroide al final {log_[-1][4] if log_ else float('nan'):+.1f} mm")
            vs_last[0] = ef; vs_vlast[0] = kf.get("vl")
            ev_f = kf.get("ev")
            if require_band and a.learn_src and kf["x"] is not None:                                                    # APRENDER el parche del origen con lo que el servo necesito en el agarre (aunque no haya llegado a converger): parche_nuevo = parche usado + desplazamiento necesario
                try:
                    st3 = read_state(); q3 = to_model({**{n: float(v) for n, v in st3.items()}}, cfg, cal)[:5]; need = (kin.fk(q3)[0] - p_m) * 1000.0
                    need2 = need[:2] + float(ef) * xh[:2] + (float(ev_f) * yh[:2] if (ev_f is not None and abs(float(ev_f)) < 4.0) else 0.0)         # la profundidad solo cuenta si es pequena: una referencia de fila equivocada (iluminacion/inclinacion) no debe contaminar el parche
                    base_ = np.array(a.comp_src if a.comp_src else a.comp_mm, float) - np.array(a.src_err, float)               # comp_src = parche + posicion real medida del peon -> quitar la posicion medida
                    if 2.0 < np.linalg.norm(need2) <= 25.0:
                        jp = Path(__file__).resolve().parent.parent / "reports/phase5_handeye/comp_destino_vs.json"; jj = json.load(open(jp))
                        if a.src not in jj.get("bloqueadas", []):
                            new_ = (base_ + need2).round(1).tolist(); jj[a.src] = new_
                            jj.setdefault("historial_" + a.src, []).append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), origen="servo de agarre", usado=base_.round(1).tolist(), necesario=need2.round(1).tolist(), nuevo=new_)); json.dump(jj, open(jp, "w"), indent=1, ensure_ascii=False)
                            print(f"   parche de {a.src} aprendido del agarre: {base_.round(1).tolist()} + {need2.round(1).tolist()} -> {new_} mm")
                except Exception as e: print(f"   (no se pudo aprender el parche del origen: {e})")
            if not done[0] and not abs(ef) <= 2.0: raise RuntimeError(f"VS continuo: no convergio (error {ef:+.1f} mm tras {a.vs_timeout_s:.0f} s): paro antes de seguir")
            if require_band and ev_f is not None:
                print(f"   VS profundidad: error final {ev_f:+.1f} mm (referencia v = {a.vs_v_ref:.0f} px)")
                if abs(ev_f) > a.vs_depth_gate_mm: raise RuntimeError(f"PUERTA de PROFUNDIDAD antes de cerrar: error {ev_f:+.1f} mm > {a.vs_depth_gate_mm} mm: no cierro")
            if require_band and not abs(ef) <= a.vs_close_tol_mm: raise RuntimeError(f"PUERTA antes de cerrar: error {ef:+.1f} mm > {a.vs_close_tol_mm} mm: no cierro")
            st2 = read_state(); q2 = to_model({**{n: float(v) for n, v in st2.items()}}, cfg, cal)[:5]; return (kin.fk(q2)[0] - p_m) * 1000.0

        def q_actual():
            estado = read_state()
            if estado is None:
                raise RuntimeError("no se pudo leer la posición del brazo")
            return to_model(estado, cfg, cal)[:5]

        def centrar_una_vez(indice, q_hover=None):
            import centrado as CE
            import cv2

            if q_hover is None:
                limite = time.monotonic() + max(1.0, a.settle_s)
                while True:
                    muestras = [q_actual()]
                    for _ in range(5):
                        time.sleep(0.05)
                        muestras.append(q_actual())
                    if np.degrees(np.ptp(muestras, axis=0)).max() <= 0.15:
                        q_hover = muestras[-1]
                        break
                    if time.monotonic() >= limite:
                        q_hover = muestras[-1]
                        break
            inicio_captura = time.perf_counter()
            una_foto = arco_agil or a.captura_unica is not None
            imagen = HC._fetch("wrist", 1, gap=0.0) if una_foto else HC._fetch("wrist", 2)
            captura_ms = (time.perf_counter() - inicio_captura) * 1000
            q_m = q_actual() if arco_agil else q_hover
            if imagen is not None:
                cv2.imwrite(str(HERE / "../reports/centrado/ultima_hover.jpg"), imagen)
            medida = CE.detectar(imagen, a.centrar, pieza=a.piece) if imagen is not None else None
            if medida is None:
                print("   CENTRADO: sin detección clara; sigo con el preagarre nominal")
                return
            p_m, R_m = kin.fk(q_m)
            descenso, agarre = S[indice + 1:indice + 3]
            radial = agarre.p0[:2] / np.linalg.norm(agarre.p0[:2])
            lateral = np.array([radial[1], -radial[0]])
            delta = (p_m[:2] - agarre.p0[:2]) * 1000
            e = CE.desfase_pieza(medida["u"], p_m[2] * 1000, float(delta @ lateral), a.piece)
            er = CE.desfase_radial(medida["v"], p_m[2] * 1000, float(delta @ radial), a.piece)
            if e is None or not np.isfinite(e):
                print("   CENTRADO: sin calibración lateral; sigo sin ajustar")
                return
            desplazamiento = (e * lateral + (er if (er is not None and np.isfinite(er)) else 0.0) * radial) / 1000
            norma_mm = float(np.linalg.norm(desplazamiento) * 1000)
            if norma_mm > a.centrar_max_mm:
                desplazamiento *= a.centrar_max_mm / norma_mm
            if a.captura_unica is not None:
                a.captura_unica.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(a.captura_unica / "hover.png"), imagen):
                    raise RuntimeError("CENTRADO: no se pudo guardar la captura")
                meta = {
                    "camara": "wrist", "casilla": a.src, "imagen": "hover.png",
                    "tcp_mm": (p_m * 1000).tolist(), "altura_tcp_mm": float(p_m[2] * 1000),
                    "captura_y_decodificacion_ms": captura_ms,
                    "ajuste_calibrado_xy_mm": (desplazamiento * 1000).tolist(),
                }
                temporal = a.captura_unica / "captura.tmp"
                temporal.write_text(json.dumps(meta, indent=2) + "\n")
                temporal.replace(a.captura_unica / "captura.json")
            hover = descenso.p0.copy()
            hover[:2] += desplazamiento
            descenso.p0 = hover
            descenso.p1 = agarre.p0 + np.r_[desplazamiento, 0.0]
            agarre.p0 = agarre.p1 = descenso.p1
            S[:] = con_arco(S, kin, None, dst, q_m, a.max_rate * 0.85, ritmo_arco, alto=piece_h, top_z=board.top_z)
            distancia = np.linalg.norm(hover - p_m)
            duracion = a.speed * max(0.35, 1.875 * distancia / 0.035) if arco_agil else max(0.8, distancia / 0.012)
            correccion = Segment(p_m, hover, R_m[:, 2], descenso.z0, descenso.x_des, duracion, label="centrado origen")
            metodo = "un fotograma" if una_foto else "promedio de dos fotogramas"
            print(f"   CENTRADO: {metodo}, {captura_ms:.1f} ms, ajuste XY {np.round(desplazamiento * 1000, 1)} mm")
            run_ticks(correccion)

        def centrar_hibrido(indice):
            inicio = time.perf_counter()
            descenso, agarre = S[indice + 1:indice + 3]
            objetivo = descenso.p0.copy()
            color_ibvs = a.centrar or "N"

            def aplicar(delta, etiqueta):
                q = q_actual()
                p, R = kin.fk(q)
                nuevo = p + delta
                desv_xy = np.linalg.norm(nuevo[:2] - objetivo[:2])
                if desv_xy > a.centrar_max_mm / 1000.0:
                    nuevo[:2] = objetivo[:2] + (nuevo[:2] - objetivo[:2]) * ((a.centrar_max_mm / 1000.0) / desv_xy)
                nuevo[2] = max(board.top_z + 0.035, nuevo[2])
                paso = Segment(p, nuevo, R[:, 2], R[:, 2], R[:, 0], a.speed * 0.32, label=etiqueta)
                ctrl.reset(q)
                run_ticks(paso)

            def siguiente(nombre, anterior):
                limite = time.monotonic() + 0.35
                while time.monotonic() < limite:
                    imagen, jpeg = foto(nombre)
                    if jpeg != anterior:
                        return imagen, jpeg
                    time.sleep(0.025)
                return foto(nombre)

            # Usa la pose 3D que observa la fija, actualizada tras cada corrección.
            if pbvs is not None:
                previa = None
                for _ in range(5):
                    imagen, previa = siguiente("fixed", previa)
                    T = pbvs.medir(imagen)
                    if T is None:
                        raise RuntimeError("PBVS: ArUco perdido; no continuo al agarre")
                    p_camara = T[:3, 3]
                    error = objetivo - p_camara
                    if np.linalg.norm(error) <= 0.002:
                        break
                    aplicar(error * min(0.6, 0.0025 / np.linalg.norm(error)), "PBVS")

            # Realimentación de píxeles en XY mientras se baja dentro del rango calibrado.
            radial = agarre.p0[:2] / np.linalg.norm(agarre.p0[:2])
            lateral = np.array([radial[1], -radial[0]])
            altura = min(objetivo[2], max(board.top_z + 0.071, ibvs.z_min / 1000))
            previa = None
            filtrado = None
            norma = float("nan")
            iteracion = 0
            import cv2
            from lectura_ibvs import medir_estable
            evidencia = Path(__file__).resolve().parents[1]/"reports/centrado"/("ibvs_"+time.strftime("%Y%m%d_%H%M%S"))
            evidencia.mkdir(parents=True, exist_ok=True)
            for iteracion in range(8):
                def medida_actual(imagen):
                    p_actual, _ = kin.fk(q_actual())
                    return ibvs.medir(imagen, p_actual[2]*1000, color=color_ibvs)
                def guardar_medida(n, imagen, error):
                    nombre = f"{iteracion:02d}_{n:02d}"
                    cv2.imwrite(str(evidencia/(nombre+".jpg")), imagen)
                    (evidencia/(nombre+".json")).write_text(json.dumps(None if error is None else (error*1000).tolist()))
                error = medir_estable(lambda: foto("wrist"), medida_actual, save=guardar_medida)
                q = q_actual()
                p, _ = kin.fk(q)
                filtrado = error if filtrado is None else .7 * error + .3 * filtrado
                dz = min(0.0, altura - p[2])
                norma = float(np.linalg.norm(error))
                # Si la primera lectura ya está dentro de tolerancia, empieza
                # el descenso de agarre desde la altura que acaba de medir la muñeca.
                if norma <= 0.0015 and (dz >= -0.001 or (a.vision_hibrida and iteracion == 0)):
                    break
                delta_xy = (filtrado[0] * lateral + filtrado[1] * radial) * min(0.65, 0.0025 / max(np.linalg.norm(filtrado), 1e-9))
                if iteracion == 7:
                    raise RuntimeError(f"IBVS: limite de correcciones, residual {norma*1000:.2f} mm; no bajo ni cierro")
                aplicar(np.r_[delta_xy, max(-0.003, dz)], "IBVS")
            print(f"FASE IBVS: {time.perf_counter() - inicio:.2f} s | {iteracion} correcciones | residual {norma * 1000:.2f} mm", flush=True)

            if not np.isfinite(norma) or norma > .002:
                raise RuntimeError(f"IBVS: no convergio (residual {norma*1000:.2f} mm); no bajo ni cierro")
            q = q_actual()
            p, R = kin.fk(q)
            descenso.p0, descenso.z0 = p, R[:, 2]
            descenso.p1 = agarre.p0 = agarre.p1 = np.r_[p[:2], agarre.p1[2]]
            S[:] = con_arco(S, kin, None, dst, q, a.max_rate * 0.85, ritmo_arco, q_agarre=q, alto=piece_h, top_z=board.top_z)
            print("   IBVS: listo para descenso y 6 pasos (sin verificación ni simulación)")

        def fuera_corredor_xy(p):
            semicasilla = .5 * np.array([board.sqx, board.sqy])
            return bool(np.any(np.abs(p[:2] - ref_p[:2]) > semicasilla))

        def medir_centro_visual(imagen, p, R, *, a_altura_de_agarre=False):
            import cv2

            tcp = np.eye(4)
            tcp[:3, :3] = R
            tcp[:3, 3] = p - np.r_[cs, 0.]
            camara_tablero = camara_tcp @ np.linalg.inv(tcp)
            try:
                if a.ibvs_ficha:
                    return medir_base(imagen, centro_ficha_fija, (board.sqx, board.sqy),
                                      color_ficha, reticula.K, reticula.D, camara_tablero,
                                      reticula.centro_camara, a_altura_de_agarre=a_altura_de_agarre)
                medida = reticula.medir(imagen, a.src, camara_tablero)
            except cv2.error as exc:
                raise LecturaIBVSInestable("no se pudo medir el centro con la cámara de muñeca") from exc
            return None if medida is None else medida.correccion_mm / 1000.

        evidencia_preagarre = None

        def preparar_agarre_desde_hover(indice_descenso, q, p, R):
            candidato = S.copy()
            for k in {indice_descenso, indice_descenso + 1, len(S) - 2, len(S) - 1}:
                candidato[k] = copy(S[k])
            descenso, agarre = candidato[indice_descenso:indice_descenso + 2]
            target = np.r_[p[:2], agarre.p1[2]]
            descenso.p0, descenso.p1 = p, target
            descenso.z0 = descenso.z1 = R[:, 2].copy()
            descenso.x_des = R[:, 0].copy()
            agarre.p0 = agarre.p1 = target
            agarre.z0 = agarre.z1 = descenso.z1
            agarre.x_des = descenso.x_des
            semilla = verificar_descenso(descenso, q)
            if a.soltar_en_park:
                candidato[indice_descenso + 2] = preparar_ascenso_park(descenso, semilla)
            else:
                candidato = con_arco(candidato, kin, None, dst, semilla, a.max_rate * .85, ritmo_arco,
                                     q_agarre=semilla, alto=piece_h, top_z=board.top_z, por_fases=por_fases)
                if a.regreso_directo_park:
                    verificar_regreso(candidato[-1])
            return candidato, target

        def centrar_preagarre(indice):
            import cv2
            from tempfile import mkdtemp

            nonlocal evidencia_preagarre
            carpeta = Path(mkdtemp(prefix=f"ibvs_{a.src}_", dir=HERE.parent / "reports/centrado"))
            descenso, agarre = S[indice + 1:indice + 3]
            q = q_actual()
            p, R = kin.fk(q)
            hover = descenso.p0.copy()
            if reticula is None:
                comprobar_hover_ibvs(q, g_open)
            if reticula is None and np.linalg.norm(p - hover) > .001:
                if p[2] < .065 or np.linalg.norm(p - hover) > .010:
                    raise RuntimeError("IBVS: aproximación fuera del margen de alineación")
                objetivo_R = transportar_orientacion(p, hover, R)
                ajuste_hover = Segment(p, hover, R[:, 2], objetivo_R[:, 2],
                                       (R[:, 0], objetivo_R[:, 0]), 3. * a.speed, label="asentar hover IBVS")

                def guarda_hover(_, qm, __):
                    medido, _ = kin.fk(qm)
                    if medido[2] < .065 or np.linalg.norm(medido - p) > .013:
                        raise RuntimeError("IBVS: alineación fuera del corredor elevado")

                ajuste_hover.update = guarda_hover
                preparar_ajuste_ibvs(ajuste_hover, q, g_open)
                run_ticks(ajuste_hover)
                time.sleep(.3)

            def preparar_apertura_descenso():
                estado = read_state()
                if estado is None:
                    raise RuntimeError("IBVS: faltan encoders antes de preparar la pinza")
                pose = to_model(estado, cfg, cal)
                for apertura in np.linspace(pose[5], g_descenso, 8):
                    comprobar_hover_ibvs(pose[:5], apertura)
                move_gripper(g_descenso, "apertura de descenso")
                comprobar_hover_ibvs(q_actual(), g_descenso)

            apertura_centrado = g_open
            raw_centrado = apertura_ref_raw
            tolerancia_xy = .0009
            margen_lateral = tolerancia_xy
            margen_z_bajada, margen_z_subida = .002, .002
            if reticula is not None:
                # Cierra el lazo con los dedos en la misma apertura con la que baja.
                preparar_apertura_descenso()
                apertura_centrado = g_descenso
                raw_centrado = g_to_raw(g_descenso)
                # Deja 0.3 mm de reserva por lado entre la pieza nominal y los dedos.
                espacio_por_lado_mm = (a.apertura_descenso_mm - PIECE_W[a.piece]) / 2.
                margen_lateral = (espacio_por_lado_mm - .3) / 1000.
                tolerancia_xy = min(.001, margen_lateral)
                margen_z_bajada, margen_z_subida = .003, .004
                time.sleep(.35)
                z_real_mm = kin.fk(q_actual())[0][2] * 1000
                criterio = (f"XY ≤ {TOLERANCIA_XY_M*1000:.1f} mm, eje de cierre ≤ {margen_lateral*1000:.1f} mm"
                            if a.ibvs_ficha else f"tolerancia XY {tolerancia_xy*1000:.1f} mm")
                print(f"IBVS {a.src}: centrado desde Z medida {z_real_mm:.1f} mm "
                      f"con apertura de descenso de {a.apertura_descenso_mm:.1f} mm "
                      f"({criterio}, Z por paso "
                      f"-{margen_z_bajada*1000:g}/+{margen_z_subida*1000:g} mm)", flush=True)

            def medir(imagen):
                medida = medir_peon(imagen, ref_peon["uv"])
                if medida is None or not .7 <= medida[1] / ref_peon["area"] <= 1.35:
                    return None
                return error_visual_mm(J_peon, medida[0], ref_peon["uv"]) / 1000

            if reticula is not None:
                metodo = "ficha" if a.ibvs_ficha else "retícula"
                estado = read_state()
                if estado is None or abs(estado["gripper"] - raw_centrado) > 25:
                    raise RuntimeError("IBVS: no se confirmó la apertura de descenso")
                q = to_model(estado, cfg, cal)[:5]
                p, R = kin.fk(q)
                comprobar_hover_ibvs(q, apertura_centrado)
                if fuera_corredor_xy(p):
                    raise LecturaIBVSInestable("IBVS: la pinza quedó fuera del preagarre de esta casilla")

                max_correcciones = 3 if a.ibvs_ficha else 2
                for iteracion in range(max_correcciones + 1):
                    def estimar_centro(imagen):
                        punto, orientacion = kin.fk(q_actual())
                        delta = medir_centro_visual(imagen, punto, orientacion)
                        if delta is None:
                            return None
                        centro = punto[:2] + delta
                        return None if fuera_corredor_xy(centro) else centro

                    def guardar_ventana(n, imagen, _):
                        prefijo = "ficha" if a.ibvs_ficha else "reticula"
                        cv2.imwrite(str(carpeta / f"{prefijo}_{iteracion:02d}_{n:02d}.jpg"), imagen)

                    centro, lecturas = medir_en_ventana(
                        lambda timeout: foto_peon("wrist", timeout=timeout), estimar_centro,
                        segundos=3., min_coherentes=3, espera_minima=.65, guardar=guardar_ventana, referencia=metodo,
                    )
                    q = q_actual()
                    p, R = kin.fk(q)
                    comprobar_hover_ibvs(q, apertura_centrado)
                    if fuera_corredor_xy(p):
                        raise LecturaIBVSInestable("la pinza se desplazó durante la observación")
                    objetivo = np.r_[centro, p[2]]
                    delta_xy = objetivo[:2] - p[:2]
                    norma = float(np.linalg.norm(delta_xy))
                    print(f"IBVS {a.src}: {lecturas} lecturas coherentes, ajuste estimado {norma*1000:.2f} mm",
                          flush=True)
                    confirmado = (alineacion_valida(delta_xy, R[:2, 0], margen_lateral)
                                  if a.ibvs_ficha else norma <= tolerancia_xy)
                    if confirmado:
                        break
                    if iteracion == max_correcciones:
                        raise LecturaIBVSInestable(
                            f"IBVS: residual visual de {norma*1000:.2f} mm tras {max_correcciones} correcciones"
                        )
                    orientacion = transportar_orientacion(p, objetivo, R)
                    duracion = max(.5, 1.875 * norma / .022)

                    def guarda_planar(_, qm, __):
                        pm, _ = kin.fk(qm)
                        if (fuera_corredor_xy(pm)
                                or not -margen_z_bajada <= pm[2] - p[2] <= margen_z_subida):
                            raise LecturaIBVSInestable("la corrección visual perdió el seguimiento del preagarre")

                    inclinaciones = (0., -3., 3.) if a.ibvs_ficha else (0.,)
                    for grados in inclinaciones:
                        eje = inclinar_sobre_eje_de_cierre(orientacion, grados)
                        paso = Segment(p, objetivo, R[:, 2], eje, (R[:, 0], orientacion[:, 0]),
                                       duracion, label=f"alineación de {metodo}")
                        try:
                            preparar_ajuste_ibvs(paso, q, apertura_centrado, tolerancia_m=.001)
                        except (RuntimeError, ValueError) as exc:
                            motivo = exc
                            continue
                        if grados:
                            print(f"FASE IBVS: ajuste XY con inclinación de muñeca {grados:+g}°", flush=True)
                        break
                    else:
                        raise LecturaIBVSInestable("la corrección visual queda fuera del alcance del preagarre") from motivo
                    paso.sampled = paso.requiere_asentamiento = True
                    paso.update = guarda_planar
                    run_ticks(paso)
                    time.sleep(.20)
            else:
                metodo = "silueta"
                recorrido = 0.
                for iteracion in range(5):
                    estado = read_state()
                    if estado is None:
                        raise RuntimeError("IBVS: faltan encoders")
                    q = to_model(estado, cfg, cal)[:5]
                    p, R = kin.fk(q)
                    comprobar_hover_ibvs(q, apertura_centrado)
                    angulo = np.degrees(np.arccos(np.clip((np.trace(ref_R.T @ R) - 1) / 2, -1, 1)))
                    if (abs(p[2] - ref_p[2]) > .002 or np.linalg.norm(p[:2] - ref_p[:2]) > .006
                            or angulo > 2 or abs(estado["gripper"] - raw_centrado) > 25):
                        raise RuntimeError(f"IBVS: pose fuera de calibración ({p * 1000} mm, ΔR {angulo:.1f}°)")

                    def guardar(n, imagen, _):
                        cv2.imwrite(str(carpeta / f"{iteracion:02d}_{n:02d}.jpg"), imagen)

                    delta = medir_estable(lambda: foto_peon("wrist"), medir, save=guardar)
                    if np.linalg.norm(kin.fk(q_actual())[0] - p) > .0008:
                        raise RuntimeError("IBVS: el brazo se movió durante la observación")
                    norma = float(np.linalg.norm(delta))
                    print(f"IBVS {a.src}: paso {iteracion} ({metodo}), error {delta * 1000} mm, norma {norma * 1000:.2f} mm", flush=True)
                    if norma <= tolerancia_xy:
                        break
                    if norma > .004 or iteracion == 4:
                        raise RuntimeError(f"IBVS: error de {norma*1000:.2f} mm fuera de la ventana de corrección")
                    ajuste = delta * min(.9, .0022 / norma)
                    recorrido += np.linalg.norm(ajuste)
                    if recorrido > .006:
                        raise LecturaIBVSInestable("IBVS: se agotó el recorrido de corrección")
                    objetivo = p + np.r_[ajuste, 0.]
                    orientacion = transportar_orientacion(p, objetivo, R)
                    paso = Segment(p, objetivo, R[:, 2], orientacion[:, 2],
                                   (R[:, 0], orientacion[:, 0]), 3. * a.speed, label="ajuste IBVS")

                    def guarda_planar(_, qm, __):
                        if abs(kin.fk(qm)[0][2] - p[2]) > .002:
                            raise RuntimeError("IBVS: salió del corredor elevado de corrección")

                    paso.update = guarda_planar
                    preparar_ajuste_ibvs(paso, q, apertura_centrado)
                    run_ticks(paso)
                    time.sleep(.3)

            if a.apertura_descenso_mm is not None:
                norma_estrecha = norma
                if reticula is None:
                    preparar_apertura_descenso()
                    p, _ = kin.fk(q_actual())
                    nuevo_error = medir_estable(lambda: foto_peon("wrist"), medir)
                    if np.linalg.norm(kin.fk(q_actual())[0] - p) > .0008:
                        raise RuntimeError("IBVS: la pose cambió al confirmar la apertura de descenso")
                    norma_estrecha = float(np.linalg.norm(nuevo_error))
                    if norma_estrecha > .001:
                        raise RuntimeError("IBVS: el centrado por silueta cambió al estrechar la pinza")
                medida_final = "residual visual medido" if reticula is not None else "residual visual"
                print(f"FASE IBVS: descenso con {a.apertura_descenso_mm:.1f} mm entre pads, "
                      f"{medida_final} {norma_estrecha*1000:.2f} mm", flush=True)
            q = q_actual()
            p, R = kin.fk(q)
            try:
                candidato, target = preparar_agarre_desde_hover(indice + 1, q, p, R)
            except (RuntimeError, ValueError) as exc:
                if reticula is None:
                    raise
                raise LecturaIBVSInestable("el ajuste visual no permite continuar con la trayectoria") from exc
            S[:] = candidato
            resultado = {"pasos": iteracion, "metodo": metodo, "tcp_agarre_mm": (target * 1000).tolist()}
            if reticula is not None:
                resultado.update(lecturas=lecturas, residual_visual_mm=norma * 1000,
                                 tcp_hover_mm=(p * 1000).tolist(),
                                 error_xy_hover_mm=((centro - p[:2]) * 1000).tolist())
                evidencia_preagarre = (carpeta, p, centro - p[:2])
            else:
                resultado["residual_visual_mm"] = norma_estrecha * 1000 if a.apertura_descenso_mm is not None else norma * 1000
            (carpeta / "resultado.json").write_text(json.dumps(resultado, indent=2))
            print(f"IBVS: centrado confirmado; evidencia en {carpeta}", flush=True)

        def observar_agarre(carpeta, p, R, prefijo, segundos):
            import cv2

            def guardar(n, imagen, _):
                cv2.imwrite(str(carpeta / f"{prefijo}_{n:02d}.jpg"), imagen)

            return medir_en_ventana(
                lambda timeout: foto_peon("wrist", timeout=timeout),
                lambda imagen: medir_centro_visual(imagen, p, R, a_altura_de_agarre=True),
                segundos=segundos, min_coherentes=3, espera_minima=.5, guardar=guardar,
                referencia="ficha a altura de agarre" if a.ibvs_ficha else "retícula a altura de agarre",
            )

        def diagnosticar_descenso():
            carpeta, hover, error_hover = evidencia_preagarre
            guard()
            estado = read_state()
            if estado is None:
                raise RuntimeError("Diagnóstico de agarre: faltan encoders al terminar el descenso")
            q = to_model(estado, cfg, cal)[:5]
            p, R = kin.fk(q)
            xy_ficha = centro_ficha_fija[:2] if a.ibvs_ficha else xy_of(a.src)
            radial = xy_ficha / np.linalg.norm(xy_ficha)
            resultado = {
                "casilla": a.src,
                "pieza": a.piece,
                "radio_casilla_mm": float(np.linalg.norm(xy_ficha) * 1000),
                "tcp_agarre_encoders_mm": (p * 1000).tolist(),
                "encoders_raw": {n: int(v) for n, v in estado.items()},
                "desplazamiento_xy_descenso_encoders_mm": ((p[:2] - hover[:2]) * 1000).tolist(),
                "desplazamiento_radial_descenso_encoders_mm": float((p[:2] - hover[:2]) @ radial * 1000),
                "error_radial_visual_hover_mm": float(error_hover @ radial * 1000),
                "error_radial_visual_agarre_mm": None,
            }

            try:
                delta, lecturas = observar_agarre(carpeta, p, R, "agarre", 3.)
            except LecturaIBVSInestable as exc:
                resultado["estado_vision_agarre"] = str(exc)
                print(f"DIAGNÓSTICO: {exc}; revisar las fotos de agarre", flush=True)
            else:
                resultado.update(error_xy_visual_agarre_mm=(delta * 1000).tolist(),
                                 error_radial_visual_agarre_mm=float(delta @ radial * 1000),
                                 lecturas_agarre=lecturas)
                print(f"DIAGNÓSTICO: error radial visual {error_hover @ radial * 1000:+.2f} mm"
                      f" en hover y {delta @ radial * 1000:+.2f} mm al bajar"
                      " (positivo: la ficha está más lejos de la base que el centro estimado de la pinza)",
                      flush=True)
            (carpeta / "descenso.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
            print(f"DIAGNÓSTICO: evidencia de agarre en {carpeta}", flush=True)

        def comprobar_centrado_antes_de_cerrar(indice):
            nonlocal q_prev

            carpeta, hover, _ = evidencia_preagarre
            margen_lateral = ((a.apertura_descenso_mm - PIECE_W[a.piece]) / 2. - .3) / 1000.
            radial = centro_ficha_fija[:2] / np.linalg.norm(centro_ficha_fija[:2])
            q = q_actual()
            p_inicial, _ = kin.fk(q)
            observaciones = []

            def observar(prefijo):
                guard()
                q = q_actual()
                p, R = kin.fk(q)
                try:
                    delta, lecturas = observar_agarre(carpeta, p, R, prefijo, 1.5)
                except LecturaIBVSInestable as exc:
                    print(f"FASE IBVS agarre: {exc}", flush=True)
                    observaciones.append(dict(vista=prefijo, tcp_mm=(p*1000).tolist(), error=str(exc)))
                    return q, p, R, None
                print(f"FASE IBVS agarre: error XY {np.linalg.norm(delta)*1000:.2f} mm, "
                      f"radial {delta @ radial * 1000:+.2f} mm ({lecturas} imágenes)", flush=True)
                observaciones.append(dict(vista=prefijo, tcp_mm=(p*1000).tolist(),
                                          error_xy_mm=(delta*1000).tolist(), lecturas=lecturas))
                return q, p, R, delta

            def vertical(desde, hasta, R, etiqueta):
                tramo = Segment(desde, hasta, R[:, 2], R[:, 2], R[:, 0],
                                max(.6, 1.875 * abs(hasta[2] - desde[2]) / .035), label=etiqueta)
                tramo.sampled = tramo.requiere_asentamiento = True
                return tramo

            def ejecutar(q, *tramos):
                nonlocal q_prev
                q_prev = q.copy()
                ctrl.reset(q)
                for tramo in tramos:
                    run_ticks(tramo)

            def reobservar_arriba(q, p, R, intento):
                vista = p + [0., 0., .010]
                subir = vertical(p, vista, R, "elevar para observar agarre")
                volver = vertical(vista, p, R, "descenso tras observar agarre")
                try:
                    q_vista = verificar_descenso(subir, q)
                    verificar_descenso(volver, q_vista)
                except (RuntimeError, ValueError) as exc:
                    print(f"FASE IBVS agarre: reobservación local no alcanzable ({exc})", flush=True)
                    return q, p, R, None
                print("FASE IBVS agarre: nueva observación local 10 mm más arriba", flush=True)
                ejecutar(q, subir)
                q_vista, p_vista, _, delta = observar(f"reobservacion_agarre_{intento}")
                ejecutar(q_vista, volver)
                q = q_actual()
                p, R = kin.fk(q)
                # Trasladar el residual a la pose medida de cierre, también si hubo deriva XY.
                delta = None if delta is None else p_vista[:2] + delta - p[:2]
                return q, p, R, delta

            def comprobar_ajuste(qm, apertura):
                comprobar_hover_ibvs(qm, apertura)
                if fuera_corredor_xy(kin.fk(qm)[0]):
                    raise LecturaIBVSInestable("IBVS agarre: corrección fuera de la casilla")

            anterior = None
            reobservado = False
            try:
                for intento in range(3):
                    etiqueta = "antes_cierre" if not intento else f"cierre_corregido_{intento}"
                    q, p, R, delta = observar(etiqueta)
                    if delta is None and not reobservado:
                        q, p, R, delta = reobservar_arriba(q, p, R, intento)
                        reobservado = True
                    if delta is None:
                        if anterior is None:
                            print("FASE IBVS agarre: sin lectura local; se conserva el centrado previo",
                                  flush=True)
                            return
                        raise LecturaIBVSInestable("IBVS agarre: no se pudo verificar el ajuste; pinza abierta")
                    tolerancia = .002 if intento else .0012
                    if alineacion_valida(delta, R[:2, 0], margen_lateral, tolerancia_m=tolerancia):
                        return
                    if intento == 2:
                        raise LecturaIBVSInestable("IBVS agarre: persiste el desfase tras dos correcciones; pinza abierta")
                    destino_visual = p[:2] + delta
                    if np.linalg.norm(delta) > .005 or fuera_corredor_xy(destino_visual):
                        raise LecturaIBVSInestable("IBVS agarre: la ficha queda fuera de la corrección local; pinza abierta")

                    # Corrige en la altura de preagarre para pasar por encima de las vecinas.
                    ajuste = paso_centrado_agarre(delta, anterior)
                    anterior = delta
                    alto = np.r_[p[:2], hover[2]]
                    objetivo = alto + np.r_[ajuste, 0.]
                    if fuera_corredor_xy(objetivo) or np.linalg.norm(objetivo[:2] - p_inicial[:2]) > .005:
                        raise LecturaIBVSInestable("IBVS agarre: corrección acumulada fuera de la casilla")
                    orientacion = transportar_orientacion(alto, objetivo, R)
                    subir = vertical(p, alto, R, "elevar para corregir agarre")
                    ajustar = Segment(alto, objetivo, R[:, 2], orientacion[:, 2], (R[:, 0], orientacion[:, 0]),
                                      max(.5, 1.875 * np.linalg.norm(ajuste) / .022),
                                      label="recentrar agarre en altura")
                    q_alto = verificar_descenso(subir, q)
                    q_corregido = preparar_ajuste_ibvs(ajustar, q_alto, g_descenso, tolerancia_m=.001,
                                                       comprobar=comprobar_ajuste)
                    candidato, _ = preparar_agarre_desde_hover(indice - 1, q_corregido, objetivo, orientacion)
                    bajar = candidato[indice - 1]
                    for tramo in (ajustar, bajar):
                        tramo.sampled = tramo.requiere_asentamiento = True
                    print(f"FASE IBVS agarre: corrección {intento + 1}/2 de "
                          f"{np.linalg.norm(ajuste)*1000:.2f} mm en altura", flush=True)
                    ejecutar(q, subir, ajustar, bajar)
                    S[:] = candidato
            finally:
                (carpeta / "observaciones_agarre.json").write_text(json.dumps(observaciones, indent=2))

        def centrar_final(indice):
            """Cierra el lazo visual en XY desde la altura REAL de cierre, antes de tocar la pinza."""
            import cv2
            from servo_hibrido import foto as foto_local
            if modelo_local is None:
                print("   AGARRE LOCAL: falta calibracion; solo inspeccion con pinza abierta")
                return
            from localize_platform import load_intrinsics
            K_local, D_local, *_ = load_intrinsics("wrist")
            tracker_local = TemplateFeature(modelo_local.ref, K_local, D_local)
            inicio = time.monotonic()
            carpeta = Path(__file__).resolve().parents[1] / "reports/centrado" / ("final_" + time.strftime("%Y%m%d_%H%M%S"))
            carpeta.mkdir(parents=True, exist_ok=True)
            estado = read_state()
            q = to_model(estado, cfg, cal)[:5]
            origen, R = kin.fk(q)
            modelo_local.previous = None
            basis = base_local(origen)
            modelo_local.validate_pose(origen, R, estado["gripper"])
            previous = [None]
            records = []
            def observe():
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    imagen, jpeg = foto_local("wrist")
                    if jpeg != previous[0]:
                        previous[0] = jpeg
                        break
                    time.sleep(.08)
                else:
                    raise RuntimeError("Agarre local: fotograma repetido; pinza abierta")
                estado = read_state()
                if estado is None:
                    raise RuntimeError("Agarre local: encoders incompletos")
                q = to_model(estado, cfg, cal)[:5]
                p, R = kin.fk(q)
                modelo_local.validate_pose(p, R, estado["gripper"])
                measurement = tracker_local.measure(imagen)
                measurement['height_mm'] = float(p[2]*1000)
                cv2.imwrite(str(carpeta / f"medida_{len(records):02d}.jpg"), imagen)
                time.sleep(.08)
                return measurement, (basis.T @ (p-origen)*1000)[:2]
            def move(delta_mm):
                nonlocal q_prev
                q = q_actual()
                p, R = kin.fk(q)
                target = p + basis[:, :2] @ delta_mm / 1000
                if np.linalg.norm(target[:2]-origen[:2]) > .006:
                    raise RuntimeError("Agarre local: correccion fuera del entorno local")
                paso = Segment(p, target, R[:, 2], R[:, 2], R[:, 0], a.speed*.8, label="centrado final")
                ctrl.reset(q)
                q_prev = q.copy()
                run_ticks(paso)
                time.sleep(.2)
            def log(record):
                records.append(record)
                (carpeta / "medidas.json").write_text(json.dumps(records, indent=2))
            result = cerrar_centrado(modelo_local, observe, move, log)
            q = q_actual()
            p, R = kin.fk(q)
            agarre = S[indice]
            agarre.p0 = agarre.p1 = p.copy()
            agarre.z0 = agarre.z1 = R[:, 2].copy()
            agarre.x_des = R[:, 0].copy()
            S[:] = con_arco(S, kin, None, dst, q, a.max_rate*.85, ritmo_arco, q_agarre=q, alto=piece_h, top_z=board.top_z)
            (carpeta / "resultado.json").write_text(json.dumps(result, indent=2))
            print(f"FASE centrado final: {time.monotonic()-inicio:.2f} s | {result['corrections']} correcciones | residual {result['error_mm']:.2f} mm | 3 imagenes confirmadas", flush=True)

        def centrar_preagarre_con_reintentos(indice):
            nonlocal q_prev
            try:
                centrar_preagarre(indice)
                return
            except LecturaIBVSInestable as exc:
                if reticula is None:
                    raise
                motivo = exc

            centro_tablero = board.a1 + 4. * np.array([board.sqx, board.sqy]) + cs
            hacia_centro = centro_tablero - ref_p[:2]
            hacia_centro *= .003 / max(.003, np.linalg.norm(hacia_centro))
            hacia_centro_y_arriba = np.r_[hacia_centro, .0025]
            vistas = (
                ("elevar 3 mm", np.array([0., 0., .003]), 0.),
                ("acercar 3 mm hacia el centro del tablero y elevar 2.5 mm", hacia_centro_y_arriba, 0.),
                ("elevar y acercar con inclinación de muñeca de −3°", hacia_centro_y_arriba, -3.),
                ("elevar y acercar con inclinación de muñeca de +3°", hacia_centro_y_arriba, 3.),
            )
            reobservaciones = 0
            for nombre, desplazamiento, inclinacion_deg in vistas:
                q = q_actual()
                p, R = kin.fk(q)
                objetivo = p + desplazamiento
                if fuera_corredor_xy(p) or fuera_corredor_xy(objetivo):
                    continue
                orientacion = transportar_orientacion(p, objetivo, R)
                # Inclinar alrededor del eje de cierre da margen al flexor de muñeca.
                z_objetivo = inclinar_sobre_eje_de_cierre(orientacion, inclinacion_deg)
                vista = Segment(p, objetivo, R[:, 2], z_objetivo,
                                (R[:, 0], orientacion[:, 0]), .8, label="reobservación IBVS")
                vista.sampled = vista.requiere_asentamiento = True
                piso_local_mm = altura_dedos_mm(q, g_descenso) - 4.

                def comprobar_vista(qm, apertura):
                    comprobar_hover_ibvs(qm, apertura)
                    pm, _ = kin.fk(qm)
                    if fuera_corredor_xy(pm):
                        raise RuntimeError("IBVS: la reobservación salió de la casilla en XY")
                    dedos_mm = altura_dedos_mm(qm, apertura)
                    if dedos_mm < piso_local_mm:
                        raise PreagarreBajo(
                            f"IBVS: dedos a {dedos_mm:.1f} mm durante la reobservación; mínimo local {piso_local_mm:.1f} mm"
                        )

                try:
                    preparar_ajuste_ibvs(vista, q, g_descenso, tolerancia_m=.001, comprobar=comprobar_vista)
                except (RuntimeError, ValueError) as exc:
                    print(f"FASE IBVS: {nombre} no disponible ({exc})", flush=True)
                    continue
                print(f"FASE IBVS: {motivo}. Nueva observación local: {nombre}.", flush=True)
                guard()
                send_arm(q_to_raw(q, cfg, cal))
                q_prev = q.copy()
                ctrl.reset(q)
                run_ticks(vista)
                reobservaciones += 1
                try:
                    centrar_preagarre(indice)
                    return
                except LecturaIBVSInestable as exc:
                    motivo = exc
                    if reobservaciones == 2:
                        break
            raise LecturaIBVSInestable(
                f"IBVS {a.src}: centrado sin confirmar tras reobservar cerca de la casilla ({motivo}); sin iniciar descenso"
            ) from motivo

        inicio_salida = time.perf_counter()
        for indice in range(i0, i1 + 1):
            seg = S[indice]
            print(f"\n>> {seg.label}"); gcmd = seg.gripper
            if seg.label == "soltar" and gcmd is not None: gcmd = g_rel                                   # al soltar, apertura mas cerrada
            if a.vs_pick and seg.label == "cerrar":                  # 2o servo: a la altura de agarre y ANTES de cerrar, para que los pads no empujen la pieza al cerrar
                dvs = vs_center(require_band=True); dvs[2] = 0.0; print(f"   VS (altura de agarre): desplazamiento {np.round(dvs[:2],1)} mm")
                for sg in S[S.index(seg):S.index(seg) + 2]:
                    if isinstance(sg, Segment): sg.p0 = sg.p0 + dvs / 1000.0; sg.p1 = sg.p1 + dvs / 1000.0
            if seg.label == "descenso destino" and held_off[0]:                                    # compensar el desfase de la pieza en los pads: el punto de suelta se desplaza -desfase (radial del destino)
                _i = S.index(seg); u_d = np.asarray(seg.p1[:2], float); u_d = u_d / (np.linalg.norm(u_d) + 1e-9); sh_d = -np.array([u_d[0] * held_off[0], u_d[1] * held_off[0], 0.0]) / 1000.0
                seg.p1 = seg.p1 + sh_d
                for sg in S[_i + 1:_i + 3]:
                    if isinstance(sg, Segment): sg.p0 = sg.p0 + sh_d; sg.p1 = sg.p1 + sh_d
                print(f"   ALINEACION: punto de suelta desplazado {-held_off[0]:+.1f} mm en la direccion radial del destino")
            if a.alinear and not a.centrar and seg.label == "cerrar" and not a.stop_before_close:              # ALINEACION con la camara de muneca ANTES de cerrar: la base de la pieza respecto al centro de los pads (direccion radial); el cierre ya centra la tangencial
                try:
                    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "camera_calib")); from alinear_pieza import desfase; from localize_platform import load_intrinsics as _li
                    Kw_, Dw_, _, _ = _li("wrist"); time.sleep(0.35); meds = []
                    for _i in range(5):
                        fr_ = HC._fetch("wrist", 1); fr_ = fr_ if fr_ is not None else HC.grab_wrist(); r_, msg_ = desfase(fr_, float(info.get("tilt_deg", 12.0)), K=Kw_, D=Dw_, color=a.alinear_color)
                        if r_ is not None: meds.append((r_["rad_mm"], r_["tan_mm"]))
                        time.sleep(0.2)
                    if len(meds) >= 3:
                        rad_, tan_ = float(np.median([m[0] for m in meds])), float(np.median([m[1] for m in meds])); print(f"   ALINEACION: pieza respecto al centro de los pads: radial {rad_:+.1f} mm, tangencial {tan_:+.1f} mm ({len(meds)} medidas)")
                        if abs(rad_) > a.alinear_umbral_mm and abs(rad_) <= a.alinear_max_mm:
                            if a.alinear_modo == "agarre":                                                   # corregir el TCP antes de cerrar (mueve los pads hacia/lejos de las vecinas)
                                u_ = np.asarray(seg.p0[:2], float); u_ = u_ / (np.linalg.norm(u_) + 1e-9); sh_ = np.array([u_[0] * rad_, u_[1] * rad_, 0.0]) / 1000.0
                                for sg in S[S.index(seg):S.index(seg) + 2]:
                                    if isinstance(sg, Segment): sg.p0 = sg.p0 + sh_; sg.p1 = sg.p1 + sh_
                                print(f"   ALINEACION: corrijo el TCP {rad_:+.1f} mm en la direccion radial antes de cerrar")
                            else: held_off[0] = rad_; print(f"   ALINEACION: la pieza queda {rad_:+.1f} mm FUERA del centro de los pads (direccion radial): no muevo los pads; lo compenso en el destino")
                        elif abs(rad_) > a.alinear_max_mm: print(f"   ALINEACION: desfase radial {rad_:+.1f} mm > {a.alinear_max_mm} mm: medida dudosa, no corrijo")
                    else: print(f"   ALINEACION: no pude medir la pieza ({len(meds)}/5 medidas validas): cierro sin corregir")
                except Exception as e_: print(f"   (alineacion no evaluable: {e_})")
            if a.arco_continuo and a.centrado_final and seg.label == "cerrar":
                centrar_final(indice)
            if ref_peon is not None and seg.label == "cerrar":
                p_antes, _ = kin.fk(q_actual())
                if np.linalg.norm(p_antes - seg.p0) > .002:
                    raise RuntimeError("IBVS: el descenso no alcanzó el objetivo corregido; pinza abierta")
            if a.stop_before_close and seg.label == "cerrar":
                time.sleep(.5)
                if evidencia_preagarre is not None:
                    diagnosticar_descenso()
                else:
                    import cv2
                    cv2.imwrite(str(HERE.parent / "reports/phase5_handeye/antes_de_cerrar_muneca.jpg"),
                                HC.grab_wrist())
                print("DIAGNÓSTICO: pinza abierta a altura de agarre; brazo sosteniendo la pose", flush=True)
                break
            if a.ibvs_ficha and seg.label == "cerrar":
                comprobar_centrado_antes_de_cerrar(indice)
            if gcmd is not None:
                pos, target = move_gripper(gcmd, seg.label); print(f"   gripper: objetivo {target}, raw final {pos}")
            quieto_ = (a.agil or a.arco_continuo) and seg.label in ("cerrar", "soltar")                   # cerrar y soltar: solo se mueve el gripper; recolocar el brazo aqui lo hacia bailar y golpear vecinas
            if not a.arco_continuo and not isinstance(seg, JointSegment) and not quieto_:                  # REALINEACION: si la pose actual no es la de inicio del segmento (posicion/orientacion), ir primero por articulaciones al IK exacto del inicio
                st0 = read_state(); qm0 = to_model({**{n: float(v) for n, v in st0.items()}}, cfg, cal)[:5]; p_m, R_m = kin.fk(qm0)
                err_o = float(np.degrees(np.arccos(np.clip(R_m[:, 2] @ (seg.z0 / np.linalg.norm(seg.z0)), -1, 1)))); err_p = float(np.linalg.norm(p_m - seg.p0) * 1000)
                if err_o > a.realign_deg or err_p > a.realign_mm:
                    xd0 = seg.x_des[0] if isinstance(seg.x_des, tuple) else seg.x_des
                    q_t, inf_t = kin.ik_multi(seg.p0, seg.z0, xd0, q0=qm0, tries=8, margin=0.08)
                    if not inf_t["ok"]: raise RuntimeError(f"la pose de inicio de '{seg.label}' no esta alineada (orientacion {err_o:.1f} deg, posicion {err_p:.1f} mm) y no hay IK para realinear")
                    T_re = max(2.0, float(np.max(np.abs(q_t - qm0))) / 0.25)
                    print(f"   realineacion previa: orientacion {err_o:.1f} deg, posicion {err_p:.1f} mm -> articular {T_re:.1f} s")
                    q_prev = qm0.copy(); ctrl.reset(qm0); run_ticks(JointSegment(qm0, q_t, T_re, label="realineacion")); ctrl.reset(q_prev)
            if a.vs_pick and a.vs_hover and seg.label == "descenso" and not vs_done[0]:         # 1er servo: en el hover, DESPUES de la realineacion (asi esta ya en la pose desde la que baja)
                vs_done[0] = True; dvs = vs_center()
                if abs(vs_last[0]) > a.vs_abort_mm: raise RuntimeError(f"VS (hover): no convergio (error {vs_last[0]:+.1f} mm > {a.vs_abort_mm} mm tras {a.vs_iters} iteraciones): paro antes de bajar")
                dvs[2] = 0.0; vs_hover_shift[:] = dvs[:2]; print(f"   VS (hover): desplazamiento aplicado al origen {np.round(dvs[:2],1)} mm")
                for sg in S[S.index(seg):S.index(seg) + 3]:          # descenso, cerrar, ascenso con pieza
                    if isinstance(sg, Segment): sg.p0 = sg.p0 + dvs / 1000.0; sg.p1 = sg.p1 + dvs / 1000.0
            q_hover = run_ticks(seg) if not quieto_ else None
            if a.arco_continuo and seg.label == "a hover origen":
                if a.salida_directa_park:
                    print(f"FASE salida de PARK a hover: {time.perf_counter() - inicio_salida:.2f} s", flush=True)
                if a.solo_aproximacion:
                    print("APROXIMACION COMPLETADA: sobre la pieza, pinza abierta; sin descenso ni cierre")
                    break
                if usa_ibvs:
                    inicio_ibvs = time.perf_counter()
                    centrar_preagarre_con_reintentos(indice)
                    print(f"FASE IBVS confirmado: {time.perf_counter() - inicio_ibvs:.2f} s", flush=True)
                    if a.solo_ibvs:
                        print("SOLO IBVS: termina sobre la casilla, con la pinza abierta.", flush=True)
                        break
                    continue
                if a.solo_centrado_final or a.centrar_casilla:
                    continue
                if hibrido:
                    centrar_hibrido(indice)
                else:
                    centrar_una_vez(indice, q_hover)
            elif a.centrar and seg.label == "a hover origen":                  # CENTRADO: medir la pieza desde arriba y desplazar las etapas del origen antes de bajar
                try:
                    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "camera_calib")); import cv2, centrado as CE; time.sleep(0.2 if a.centrado_rapido else 0.4); us_ = []; vs_ = []; n_img_ = 2 if a.centrado_rapido else 3
                    for _i in range(12):                                             # hasta 3 detecciones, reintentando
                        fr_ = HC._fetch("wrist", 1); t_esp_ = time.time()
                        while fr_ is None and time.time() - t_esp_ < 15.0:              # la camara se desconecta a veces del USB y vuelve en unos segundos: se espera arriba (el brazo sostiene)
                            if time.time() - t_esp_ < 0.5: print("   CENTRADO: sin imagen de la muneca, espero a que vuelva...", flush=True)
                            time.sleep(0.6); fr_ = HC._fetch("wrist", 1)
                        if fr_ is None: raise RuntimeError("CENTRADO: la camara de muneca no volvio en 15 s (revisa el cable USB): paro ARRIBA")
                        r_ = CE.detectar(fr_, a.centrar, pieza=a.piece)
                        if r_ is not None: us_.append(r_["u"]); vs_.append(r_["v"])
                        if len(us_) >= n_img_: break
                        time.sleep((0.07 if a.centrado_rapido else 0.12) if _i < 3 else 0.35)
                    cv2.imwrite(str(Path(__file__).resolve().parent.parent / "reports/centrado/ultima_hover.jpg"), fr_)
                    i_ = S.index(seg); g_ = [s for s in S if s.label == "cerrar"][0].p0; u_ = np.asarray(g_[:2]) / np.linalg.norm(g_[:2]); t_ = np.array([-u_[1], u_[0]]); t_ = t_ if t_[0] >= 0 else -t_
                    st_ = read_state(); p_ = kin.fk(to_model({**{n: float(v) for n, v in st_.items()}}, cfg, cal)[:5])[0]; d_ = float((p_[:2] - g_[:2]) @ t_) * 1000
                    e_ = CE.desfase_pieza(float(np.median(us_)), float(p_[2] * 1000), d_, a.piece) if len(us_) >= 2 else None
                    er_ = CE.desfase_radial(float(np.median(vs_)), float(p_[2] * 1000), float((p_[:2] - g_[:2]) @ u_) * 1000, a.piece) if len(vs_) >= 2 else None
                    if er_ is not None and abs(er_) > a.centrar_max_mm: print(f"   CENTRADO delante-atras: {er_:+.1f} mm > {a.centrar_max_mm} mm: medida dudosa, no corrijo"); er_ = None
                    if er_ is not None: print(f"   CENTRADO delante-atras: pieza a {er_:+.1f} mm del punto de agarre (+ = lejos de la base)")
                    if e_ is None: raise RuntimeError(f"CENTRADO: no veo la pieza ({len(us_)}/3 detecciones): paro ARRIBA, antes de bajar (bajar sin corregir puede empujarla)")
                    elif abs(e_) > a.centrar_max_mm: print(f"   CENTRADO: desfase {e_:+.1f} mm > {a.centrar_max_mm} mm: medida dudosa, no corrijo")
                    else:
                        sh_ = np.array([t_[0] * e_ + u_[0] * (er_ or 0.0), t_[1] * e_ + u_[1] * (er_ or 0.0), 0.0]) / 1000.0; print(f"   CENTRADO: pieza a {e_:+.1f} mm del punto de agarre: corrijo antes de bajar")
                        for sg in S[i_ + 1:]:
                            if sg.label not in ("descenso", "cerrar", "ascenso con pieza", "descenso destino"): break
                            if getattr(sg, "sampled", False):                       # el trayecto optimizado empieza desplazado y vuelve suavemente a su destino
                                w_ = np.linspace(0.0, 1.0, len(sg.P)); w_ = 1.0 - w_ * w_ * (3 - 2 * w_); sg.P = sg.P + w_[:, None] * sh_; sg.V = np.gradient(sg.P, sg.dt, axis=0); break
                            if sg.label == "descenso destino": break
                            sg.p0 = sg.p0 + sh_; sg.p1 = sg.p1 + sh_
                except RuntimeError: raise
                except Exception as ex_: print(f"   (centrado no evaluable: {ex_})")
            if a.vs_pick and not a.no_lift_gate and seg.label in ("cerrar", "ascenso con pieza"):          # PUERTA tras el ascenso: el peon debe seguir entre los pads (misma posicion/tamano en la imagen) aunque la camara haya subido
                try:
                    c_ = None
                    for _try in range(4):                                                           # el fotograma puede salir borroso o sobreexpuesto justo tras moverse
                        fr_ = HC._fetch("wrist", 1); fr_ = fr_ if fr_ is not None else HC.grab_wrist(); c_ = VB.centroid(fr_)
                        if c_ is not None and c_["area"] > 3000: break
                        time.sleep(0.3)
                    if seg.label == "cerrar": grasp_ref[0] = c_
                    elif grasp_ref[0] is not None:
                        r0 = grasp_ref[0]
                        if c_ is None or c_["area"] < 0.35 * r0["area"] or abs(c_["u"] - r0["u"]) > 110 or abs(c_["v"] - r0["v"]) > 80:
                            raise RuntimeError(f"PUERTA tras el ascenso: el peon NO sube con los pads (area {0 if c_ is None else c_['area']:.0f} vs {r0['area']:.0f}, u {None if c_ is None else round(c_['u'])} vs {round(r0['u'])}, v {None if c_ is None else round(c_['v'])} vs {round(r0['v'])}): paro")
                        if vs_vlast[0] is not None:                                                                       # agarre CONFIRMADO: esa fila del peon pasa a ser la referencia de profundidad de la casilla (media movil)
                            jp = Path(__file__).resolve().parent.parent / "reports/phase5_handeye/comp_destino_vs.json"; jj = json.load(open(jp)); vr = jj.setdefault("v_ref", {}); vr[a.src] = round(float(vs_vlast[0]) if a.src not in vr else 0.7 * vr[a.src] + 0.3 * float(vs_vlast[0]), 1); json.dump(jj, open(jp, "w"), indent=1, ensure_ascii=False)
                        print(f"   PUERTA ascenso OK: area {c_['area']/r0['area']:.2f}, du {c_['u']-r0['u']:+.0f} px, dv {c_['v']-r0['v']:+.0f} px")
                except RuntimeError: raise
                except Exception as e: print(f"   (puerta de ascenso no evaluable: {e})")
            if not a.arco_continuo and seg.label in ("cerrar", "ascenso con pieza", "descenso destino", "soltar", "retirada"):      # evidencia visual de cada fase critica (camara de muneca)
                try:
                    import cv2; cv2.imwrite(str(Path(__file__).resolve().parent.parent / f"reports/phase5_handeye/seq_{seg.label.replace(' ', '_')}.jpg"), HC.grab_wrist())
                except Exception: pass
        if a.regreso_directo_park:
            inicio_regreso = time.perf_counter()
            q_salida = q_actual()
            if a.soltar_en_park:
                tramos = S[-1].regreso_con_captura(q_salida)
            else:
                tramos = plan_regreso_directo(q_salida, q_park_final, kin, cp, board.top_z, g_rel, rapido=a.centrar_casilla)
            for tramo in tramos:
                print(f"\n>> {tramo.label}", flush=True)
                run_ticks(tramo)
            print(f"FASE regreso directo a PARK: {time.perf_counter() - inicio_regreso:.2f} s", flush=True)
            if a.soltar_en_park:
                live_status.publish(f"{a.src}->{a.dst}", phase="soltar en PARK")
                pos, _ = move_gripper(g_rel, "soltar en PARK")
                print(f"FASE suelta en PARK: apertura parcial de {.8 + 14.4*g_rel:.1f} mm, raw {pos}", flush=True)
        st = read_state(); q_end = to_model({**{n: float(v) for n, v in st.items()}}, cfg, cal)[:5]
        ultima_etapa = a.until
        if a.stop_before_close:
            ultima_etapa = "descenso (pinza abierta)"
        elif a.solo_ibvs:
            ultima_etapa = "centrado IBVS"
        elif a.soltar_en_park:
            ultima_etapa = "soltar en PARK"
        print(f"\nETAPAS COMPLETADAS ({a.from_label} -> {ultima_etapa}). TCP segun encoders: {np.round(kin.fk(q_end)[0]*1000,1)} mm | gripper raw {st['gripper']}. SOSTENIENDO con torque.")
        post = bool(a.auto_medir and a.until == LABELS[-1] and not a.stop_before_close)
    except BaseException as e:
        if (isinstance(e, RuntimeError) and plan_en_curso and a.centrar_casilla
                and a.vision_hibrida and a.salida_directa_park and not a.reanudar_agarre):
            from ruta import estado_brazo

            if estado_brazo([raw0[n] for n in ARM]) == "park":
                print(f"PLAN NO DISPONIBLE: {e}", flush=True)
                return PLAN_NO_DISPONIBLE
        if hold:
            for n, i in ids.items():
                p = d.r2(i, 56)
                if p is not None:
                    try: d.goal(i, p)
                    except Exception: pass
        print("!!! DETENIDO:", e, "-> objetivo = posicion actual en todos los servos (el gripper NO se abre); SOSTENIDO." if hold else "")
        raise
    finally:
        try:
            if 'servo_fast' in dir() and servo_fast[0]: set_fast(False)
        except Exception: pass
        for (i, reg), v0 in gains_orig.items():
            for _t in range(5):
                try:
                    d.w1(i, reg, v0); time.sleep(0.02)
                    if d.r1(i, reg) == v0: break
                except Exception: pass
            else: print(f"!!! NO PUDE RESTAURAR el registro {reg}={v0} del servo {i}")
        if gains_orig: print("[ganancias originales restauradas]")
        d.close()
    if post:                                                    # DESPUES de soltar la conexion al bus: aparcar, medir con la camara fija (bordes de casilla + base del peon) y actualizar el parche de destino
        import subprocess; root = Path(__file__).resolve().parent.parent
        print("\n[auto_medir] aparcando y midiendo el destino con la camara fija...")
        if subprocess.run([str(root / "py.sh"), "control/go_park.py", "--go"], cwd=root).returncode != 0: raise SystemExit("[auto_medir] go_park fallo: no se mide")             # aparca CON torque (en park el hombro no carga ~0 mA): asi la siguiente jugada arranca de una pose exacta sin volver a aparcar
        time.sleep(1.5)
        cu = a.comp_dst if a.comp_dst else a.comp_mm
        subprocess.run([str(root / "py.sh"), "camera_calib/medir_destino.py", a.dst, "--comp_used", str(cu[0]), str(cu[1]), "--apply", "--out", str(root / "reports/phase5_handeye/medir_destino_ultima.jpg")], cwd=root)


if __name__ == "__main__":
    raise SystemExit(main())
