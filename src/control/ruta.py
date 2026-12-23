#!/usr/bin/env python3
"""RUTAS ENSENADAS A MANO (p. ej. park -> play).
  ./py.sh control/ruta.py grabar park_play                  # par apagado: mueve el brazo CON LA MANO; solo LEE los encoders
  ./py.sh control/ruta.py ver park_play                     # resumen y comprobacion (no mueve)
  ./py.sh control/ruta.py reproducir park_play --go         # el robot repite la ruta, suavizada y lenta
  ./py.sh control/ruta.py reproducir park_play --inversa --go [--release]      # play -> park
La ruta se guarda en reports/rutas/<nombre>.json (valores raw de los encoders). El gripper no se toca."""
import argparse, json, select, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control"))
from so101_kin import SO101Kin, load_config
from chess_board import Board
from mirror_raw_readonly import IDS, ARM, CAL, to_model
from random_squares import Driver
from calibrate_zero_readonly import Contact
from perfil_movimiento import perfil_trapecio

SUAVE = False
DIR = ROOT / "reports/rutas"; CUENTAS_RAD = 4096 / (2 * np.pi)
POSE_VIVA = ROOT / "reports/pose_viva.json"          # posicion segun los encoders mientras se reproduce (la lee el visor)


def publicar(d, fase):
    try:
        r = leer(d)
        if r is None: return
        tmp = POSE_VIVA.with_suffix(".tmp"); tmp.write_text(json.dumps(dict(ts=time.time(), fase=fase, raw=dict(zip(ARM, r))))); tmp.replace(POSE_VIVA)
    except Exception: pass                           # el visor nunca debe interrumpir el movimiento


def leer(d):
    r = [d.r2(IDS[n], 56) for n in ARM]
    return None if any(v is None or not 0 <= v <= 4095 for v in r) else r


def grabar(d, nombre, hz=30):
    encendidos = [n for n in ARM if d.r1(IDS[n], 40) != 0]
    if encendidos: raise SystemExit(f"el par esta ENCENDIDO en {encendidos}: aparca primero (go_park.py --go --release). No grabo.")
    input("Pon el brazo en PARK, sujetalo con la mano y pulsa Enter para empezar a grabar... ")
    print("GRABANDO. Mueve el brazo DESPACIO desde park hasta la pose play, dejalo quieto alli y pulsa Enter.", flush=True)
    T, Q = [], []; t0 = time.time(); k = 0
    while True:
        r = leer(d)
        if r is not None: T.append(time.time() - t0); Q.append(r)
        k += 1
        if k % hz == 0 and Q: print(f"  {T[-1]:5.1f} s  {dict(zip(ARM, Q[-1]))}", flush=True)
        if select.select([sys.stdin], [], [], 1.0 / hz)[0]: sys.stdin.readline(); break
    if len(Q) < 20: raise SystemExit("grabacion demasiado corta")
    DIR.mkdir(parents=True, exist_ok=True); f = DIR / f"{nombre}.json"
    if f.exists(): f.rename(f.with_suffix(f".antes_{time.strftime('%H%M%S')}.json"))
    f.write_text(json.dumps(dict(juntas=list(ARM), t=T, raw=Q, fecha=time.strftime("%F %T")))); print(f"guardada: {f} ({len(Q)} muestras, {T[-1]:.0f} s)")
    revisar(preparar(nombre)[0])


def preparar(nombre, vel=0.4, hz=30, *, park_calibrado=False):
    """ruta suavizada y re-temporizada: se quitan las paradas de los extremos, se filtra el temblor de la mano y se recorre a velocidad <= vel (rad/s) con arranque y frenada suaves."""
    S = forma(nombre)
    if park_calibrado:
        reposo = json.loads((ROOT.parent / "configs/park_pose.json").read_text())["raw"]
        extremo = S[0].copy()
        extremo[1:4] = [reposo[n] for n in ARM[1:4]]
        S = np.vstack([extremo, S])
    if SUAVE:
        return retemporizar(S, vel, hz)
    if nombre == RUTA:
        return perfil_transito(S, vel, 14., hz)
    if nombre == "_a_play":
        return preparar_regreso_alto(S, vel, hz)
    return retemporizar(S, vel, hz)


def forma(nombre):
    """Muestras suavizadas antes de asignarles tiempo."""
    f = DIR / f"{nombre}.json"
    if not f.exists(): raise SystemExit(f"no existe {f}: grabala primero")
    J = json.loads(f.read_text()); Q = np.array(J["raw"], float)
    mueve = np.where(np.abs(Q - Q[0]).max(1) > 8)[0]; fin = np.where(np.abs(Q - Q[-1]).max(1) > 8)[0]
    if not len(mueve): raise SystemExit("la ruta no tiene movimiento")
    Q = Q[max(mueve[0] - 1, 0): fin[-1] + 2]
    saltos = np.abs(np.diff(Q, axis=0)).max() if len(Q) > 1 else 0
    if saltos > 250: raise SystemExit(f"la grabacion tiene un salto de {saltos:.0f} cuentas entre muestras (lectura mala o movimiento brusco): repitela mas despacio")
    w = np.hanning(21); w /= w.sum(); P = np.vstack([np.repeat(Q[:1], 10, 0), Q, np.repeat(Q[-1:], 10, 0)])
    S = np.column_stack([np.convolve(P[:, j], w, "valid") for j in range(P.shape[1])]); S[0], S[-1] = Q[0], Q[-1]
    return S


def retemporizar(S, vel, hz=30):
    """recorre los puntos S a velocidad <= vel (rad/s) con arranque y frenada suaves -> (muestras, duracion)"""
    paso = np.abs(np.diff(S, axis=0)).max(1) / CUENTAS_RAD; s = np.r_[0, np.cumsum(paso)]; L = s[-1]          # longitud = suma del mayor giro de cada tramo
    dur = max(2.0, 1.875 * L / vel); u = np.linspace(0, 1, int(dur * hz) + 1); sm = L * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
    R = np.column_stack([np.interp(sm, s, S[:, j]) for j in range(S.shape[1])]); return R, dur


def perfil_transito(S, vmax, amax, hz=30):
    """Acotar tambien la aceleracion articular de las curvas, no solo la del avance."""
    speed, accel = vmax, amax/2
    for _ in range(8):
        R, T = perfil_trapecio(S, speed, accel, hz)
        v = np.diff(R, axis=0)*hz/CUENTAS_RAD
        a = np.diff(v, axis=0)*hz
        factor = max(float(np.abs(v).max(initial=0))/vmax,
                     np.sqrt(float(np.abs(a).max(initial=0))/amax))
        if factor <= 1.0001:
            return R, T
        speed /= factor*1.01
        accel /= (factor*1.01)**2
    raise ValueError("No pude acotar aceleracion del recorrido")


def alturas_recorrido(R):
    """Alturas del gripper con un solo modelo cinematico para todo el recorrido."""
    cfg = load_config(); cal = json.loads(CAL.read_text())
    cp = Contact(SO101Kin(cfg=cfg)); top = Board(cfg, "black").top_z * 1000
    return np.array([cp(to_model({**dict(zip(ARM, r)), "gripper": 3900}, cfg, cal)[:5])[2] - top for r in R])


def preparar_regreso_alto(S, vel, hz=30):
    # Acelerar solo cuando TODO el sufijo supera los 80 mm sobre el tablero.
    alturas = alturas_recorrido(S)
    bajos = np.flatnonzero(alturas < 80.)
    corte = int(bajos[-1] + 1) if len(bajos) else 0
    if corte >= len(S)-1:
        return retemporizar(S, min(vel, .6), hz)
    if corte == 0:
        return perfil_transito(S, vel, 14., hz)
    lento, tl = perfil_transito(S[:corte+1], min(vel, .6), 4., hz)
    alto, ta = perfil_transito(S[corte:], vel, 14., hz)
    R = np.vstack([lento, alto[1:]])
    # El redondeo temporal puede cortar una esquina: comprobar la altura real
    # de las muestras rapidas, sin usar solamente la trayectoria original.
    if np.min(alturas_recorrido(alto)) < 80.:
        return retemporizar(S, min(vel, .6), hz)
    return R, tl+ta


def revisar(R):
    cfg = load_config(); cal = json.loads(CAL.read_text()); kin = SO101Kin(cfg=cfg); cp = Contact(kin); top = Board(cfg, "black").top_z * 1000
    zs, tcp = [], []
    for r in R[:: max(len(R) // 80, 1)]:
        q = to_model({**dict(zip(ARM, r)), "gripper": 3900}, cfg, cal)[:5]; zs.append(cp(q)[2] - top); tcp.append(kin.fk(q)[0] * 1000)
    q = to_model({**dict(zip(ARM, R[-1])), "gripper": 3900}, cfg, cal)[:5]; p = kin.fk(q)[0] * 1000
    print(f"punto mas bajo del gripper en la ruta: {min(zs):.0f} mm sobre el tablero | pose final: TCP {np.round(p)} mm, punto mas bajo {cp(q)[2] - top:.0f} mm")
    print(f"(el rey mide 64 mm: la pose play conviene que deje el gripper por encima de ~80 mm)")
    return min(zs)


def confirmada(leer_, i, limite):
    """solo vale una alarma si TODAS las lecturas la repiten (el bus da lecturas sueltas corruptas: p. ej. 150 C)"""
    for k in range(5):
        v = leer_(i)
        if v is None or v <= limite: return None
        time.sleep(0.02)
    return v


def enviar_brazo(d, ids, raw):
    if hasattr(d, "ph") and hasattr(d, "pk"):
        from scservo_sdk import GroupSyncWrite
        packet = GroupSyncWrite(d.ph, d.pk, 42, 2)
        for n, value in zip(ARM, raw):
            value = int(round(value))
            packet.addParam(ids[n], [value & 255, (value >> 8) & 255])
        if packet.txPacket() == 0:
            return
    for n, value in zip(ARM, raw):
        d.goal(ids[n], int(round(value)))


def reproducir(d, nombre, inversa, soltar, vel, go, hz=30, reanudar=False, *, park_calibrado=False):
    R, dur = preparar(nombre, vel, hz, park_calibrado=park_calibrado)
    if inversa: R = R[::-1]
    zmin = revisar(R); print(f"{'play -> park' if inversa else 'park -> play'}: {dur:.1f} s a <= {vel} rad/s")
    if zmin < 5: raise SystemExit("la ruta pasa a menos de 5 mm del tablero: no la reproduzco")
    if not go: print("COMPROBACION (sin mover). Anade --go para ejecutar."); return
    r0 = leer(d)
    if r0 is None: raise SystemExit("lectura de encoders incompleta; reintenta")
    if reanudar:                                             # continuar desde el punto de la ruta mas cercano a donde esta el brazo
        k0 = int(np.argmin(np.abs(R - np.array(r0)).max(1)))
        if k0 >= len(R) - 2: raise SystemExit("el brazo ya esta al final de la ruta")
        print(f"reanudo en el {100 * k0 // len(R)} % de la ruta"); R, dur = retemporizar(R[k0:], vel, hz)
    lejos = {n: int(a - b) for n, a, b in zip(ARM, r0, R[0]) if abs(a - b) > 120}
    if lejos: raise SystemExit(f"el brazo no esta en el inicio de la ruta (diferencia en cuentas: {lejos}): no muevo")
    ids = {n: IDS[n] for n in ARM}; hold = False
    try:
        for n, i in ids.items(): d.setup(i, *((150, 2400) if vel > 1.1 else (60, 1500) if vel > 0.6 else (20, 600)), 400); d.goal(i, r0[ARM.index(n)])         # aceleracion y velocidad del servo acordes
        for n, i in ids.items(): d.torque_on(i)
        hold = True
        inicio = np.linspace(r0, R[0], max(2, int(np.abs(np.array(r0) - R[0]).max() / CUENTAS_RAD / vel * hz) + 1))
        for k, r in enumerate(np.vstack([inicio, R])):
            t = time.time()
            enviar_brazo(d, ids, r)
            if k % 3 == 0: publicar(d, "play a park" if inversa else "park a play")
            if k % 5 == 0:
                for n, i in ids.items():
                    c = confirmada(d.current_mA, i, 600); T_ = confirmada(d.temp, i, 58)
                    if c is not None: raise RuntimeError(f"sobrecorriente {n}: {c:.0f} mA (confirmada)")
                    if T_ is not None: raise RuntimeError(f"temperatura {n}: {T_} C (confirmada)")
            time.sleep(max(0.0, 1.0 / hz - (time.time() - t)))
        time.sleep(0.4); fin = leer(d); publicar(d, "llegada")
        for n, i in ids.items(): d.setup(i, 20, 400, 400)
        print("llegada | error (cuentas):", None if fin is None else {n: int(fin[k] - R[-1][k]) for k, n in enumerate(ARM)})
        if soltar:
            if not inversa: print("--release solo se permite al volver a park: sigo sosteniendo")
            else:
                for n, i in ids.items(): d.torque_off(i)
                hold = False; print("Torque OFF en park.")
        if hold: print("Sosteniendo con par.")
    except BaseException as e:
        if hold:
            for n, i in ids.items():
                p = d.r2(i, 56)
                if p is not None: d.goal(i, p)
        print("!!! DETENIDO:", e, "-> objetivo = posicion actual (SOSTENIDO)" if hold else ""); raise


RUTA = "park_play_alto"; VEL_PARK_PLAY = 1.8          # rad/s en la ruta alta (>= 103 mm: no pasa junto a piezas); los tramos bajos quedan a <=0.6


def estado_brazo(r):
    """'park', 'play' u 'otro' segun los encoders"""
    park = json.loads((ROOT.parent / "configs/park_pose.json").read_text())["raw"]; fin = json.loads((DIR / f"{RUTA}.json").read_text())["raw"][-1]
    if max(abs(r[k] - park[n]) for k, n in enumerate(ARM) if n != "shoulder_pan") < 60 and abs(r[0] - json.loads((DIR / f"{RUTA}.json").read_text())["raw"][0][0]) < 100: return "park"
    return "play" if max(abs(a - b) for a, b in zip(r, fin)) < 100 else "otro"


def ruta_a_play(r0):
    """desde cualquier pose ALTA o de hover: 1) tomar la forma de play sin girar el pan (sube), 2) girar arriba hasta play. Se guarda como ruta temporal."""
    play = np.array(json.loads((DIR / f"{RUTA}.json").read_text())["raw"][-1], float); r0 = np.array(r0, float); medio = play.copy(); medio[0] = r0[0]; medio[4] = r0[4]
    n = lambda a, b: max(30, int(np.abs(b - a).max() / 15))
    P = [r0] * 3 + [r0 + (medio - r0) * s for s in np.linspace(0, 1, n(r0, medio))] + [medio + (play - medio) * s for s in np.linspace(0, 1, n(medio, play))]
    (DIR / "_a_play.json").write_text(json.dumps(dict(juntas=list(ARM), t=list(range(len(P))), raw=np.round(P).tolist(), fecha="generada")))
    bajo, *resto_alturas = alturas_recorrido(np.vstack([r0, np.asarray(P)[::3]]))
    minimo = min(resto_alturas)
    if minimo < min(bajo, 40.0) - 4: raise SystemExit(f"el camino a play bajaria a {minimo:.0f} mm (ahora {bajo:.0f}): no muevo")
    return "_a_play"


def altura(r):
    cfg = load_config(); cal = json.loads(CAL.read_text()); cp = Contact(SO101Kin(cfg=cfg)); top = Board(cfg, "black").top_z * 1000
    return cp(to_model({**dict(zip(ARM, r)), "gripper": 3900}, cfg, cal)[:5])[2] - top


def ir(d, destino, vel, go, *, mantener_par=False):
    """Usa la ruta enseñada y, al llegar a PARK, conserva el par si se solicita."""
    r = leer(d)
    if r is None: raise SystemExit("lectura de encoders incompleta; reintenta")
    donde = estado_brazo(r); print(f"brazo en: {donde} -> ir a {destino}")
    if donde == destino: return
    rapida = vel or VEL_PARK_PLAY
    if donde == "park": reproducir(d, RUTA, False, False, rapida, go); return
    if donde == "otro":
        reproducir(d, ruta_a_play(r), False, False, min(rapida,.4) if SUAVE else rapida, go)                  # sale de una pose baja junto a piezas: despacio
        if not go: return
    if destino == "park":
        reproducir(d, RUTA, True, not mantener_par, rapida, go, park_calibrado=mantener_par)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("accion", choices=["grabar", "ver", "reproducir", "play", "park"]); ap.add_argument("nombre", nargs="?", default=RUTA)
    ap.add_argument("--inversa", action="store_true"); ap.add_argument("--reanudar", action="store_true", help="seguir desde donde quedo el brazo"); ap.add_argument("--release", action="store_true"); ap.add_argument("--vel", type=float, default=None, help="rad/s; por defecto 1.8 en rutas altas; <=0.6 junto al tablero"); ap.add_argument("--go", action="store_true")
    ap.add_argument("--suave", action="store_true", help="perfil minimo jerk anterior, sin aceleracion rapida")
    ap.add_argument("--mantener-par", action="store_true", help="al volver a park, conserva el par en la pose de reposo calibrada")
    a = ap.parse_args()
    if a.mantener_par and a.accion != "park":
        ap.error("--mantener-par requiere la acción park")
    global SUAVE
    SUAVE = a.suave
    tope = 1.8 if a.nombre == RUTA else 0.6
    if a.vel is not None and not 0.05 <= a.vel <= tope: ap.error(f"--vel entre 0.05 y {tope} rad/s para esta ruta")
    if a.accion not in ("play", "park") and a.vel is None: a.vel = VEL_PARK_PLAY if a.nombre == RUTA else 0.4
    if a.accion == "ver": R, dur = preparar(a.nombre, a.vel or 0.4); print(f"{dur:.1f} s"); revisar(R); return
    d = Driver(load_config()["real_robot"]["port"])
    try:
        if a.accion == "grabar": grabar(d, a.nombre)
        elif a.accion in ("play", "park"): ir(d, a.accion, a.vel, a.go, mantener_par=a.mantener_par)
        else: reproducir(d, a.nombre, a.inversa, a.release, a.vel, a.go, reanudar=a.reanudar)
    finally: d.close()


if __name__ == "__main__": main()
