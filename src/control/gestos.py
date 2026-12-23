#!/usr/bin/env python3
"""GESTOS de Cherry_Bot, a mano.
  ./py.sh control/gestos.py lista
  ./py.sh control/gestos.py saludo                          # COMPRUEBA sin mover (no abre el puerto)
  ./py.sh control/gestos.py saludo --go                     # mueve LENTO (velocidad 0.3)
  ./py.sh control/gestos.py saludo --go --velocidad 1       # a la velocidad de los gifs
  ./py.sh control/gestos.py reposo --go                     # despues de 'gana' o 'pierde': muneca a park y par apagado
Gestos: saludo, gana, pierde, come_dama, le_comen_dama. Las poses estan en gestos_datos.json (grados del modelo).
El brazo debe estar en PARK al empezar. Ctrl+C = se detiene y SOSTIENE la posicion.
Probado SOLO en simulacion. La camara fija y su soporte no estan en el modelo: primera vez lento y con la mano en la alimentacion."""
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np

AQUI = Path(__file__).resolve().parent; sys.path.insert(0, str(AQUI))
from so101_kin import SO101Kin, load_config
from chess_board import Board
from mirror_raw_readonly import IDS, ARM, CAL, to_model
from random_squares import Driver, q_to_raw
from calibrate_zero_readonly import Contact
from ruta import confirmada, publicar, leer
from visor_canal import escribir_json

DATOS = json.loads((AQUI.parents[1] / "configs/gestos_datos.json").read_text())
PARK = json.loads((AQUI.parents[1] / "configs/park_pose.json").read_text())["raw"]
PARK = {**PARK, "shoulder_pan": int(round(2048 - 95 * 4096 / 360))}    # como go_park.py: tras recogerse gira el pan a -95 grados
G_REF, GMAX, HZ = 3917.8, 5.5554, 30
VEL_ART, VEL_PINZA = 100.0, 220.0          # grados/s maximos con --velocidad 1
MUNECA = ARM.index("wrist_flex")
ESTADO_GESTO = AQUI.parent / "reports/gesto_reposo_pendiente.json"


def pinza_raw(f): return int(round(np.clip(G_REF - f * GMAX * 4096 / (2 * np.pi), 460, 3900)))


def trayectoria(nombre, q0, g0, factor):
    """muestras (q grados modelo, apertura 0..1) a HZ, con arranque y frenada suaves"""
    q, g, out = np.array(q0, float), g0, []
    for dur, meta, gm in DATOS[nombre]["pasos"]:
        meta = np.array(meta, float)
        dur = max(dur, 1.875 * np.abs(meta - q).max() / VEL_ART, 1.875 * abs(gm - g) * np.degrees(GMAX) / VEL_PINZA) / factor
        for k in range(1, max(2, int(np.ceil(dur * HZ))) + 1):
            u = k / max(2, int(np.ceil(dur * HZ))); s = u ** 3 * (10 - 15 * u + 6 * u * u)
            out.append((q + (meta - q) * s, g + (gm - g) * s))
        q, g = meta, gm
    return out


def a_raw(muestras, cfg, cal):
    R = []
    for q, g in muestras:
        r = q_to_raw(np.radians(q), cfg, cal)          # da error si alguna junta sale del rango calibrado
        R.append(([r[n] for n in ARM], pinza_raw(g)))
    return R


def comprobar(muestras, cfg, cal):
    kin = SO101Kin(cfg=cfg); cp = Contact(kin); top = Board(cfg, "black").top_z * 1000
    bajo = min(cp(np.radians(q), g * GMAX)[2] - top for q, g in [*muestras[::3], muestras[-1]])
    print(f"duracion {len(muestras) / HZ:.1f} s | punto mas bajo de la pinza: {bajo:.0f} mm sobre el tablero")
    if bajo < 15: raise SystemExit("pasa a menos de 15 mm del tablero: no lo ejecuto")


def en_park(r, margen_muneca=False):
    d = {n: r[k] - PARK[n] for k, n in enumerate(ARM)}
    ok = abs(d["shoulder_pan"]) < 100 and all(abs(d[n]) < 120 for n in ("shoulder_lift", "elbow_flex"))            # el roll no cuenta: go_park lo deja donde este
    return ok and (margen_muneca or abs(d["wrist_flex"]) < 120)


def mover(d, R, soltar, fase):
    """R = [(raw de las 5 juntas, raw de la pinza)]. Ante cualquier fallo o Ctrl+C: objetivo = posicion actual."""
    ids = [IDS[n] for n in ARM]; pinza = IDS["gripper"]; hold = False
    r0 = leer(d); g0 = d.r2(pinza, 56)
    if r0 is None or g0 is None:
        raise SystemExit("Lectura incompleta de los encoders al iniciar el gesto.")
    try:
        for i, r in zip(ids, r0): d.setup(i, 90, 2400, 400); d.goal(i, r)
        d.setup(pinza, 30, 2000, 250); d.goal(pinza, g0)
        for i in ids + [pinza]: d.torque_on(i)
        hold = True
        for k, (r, g) in enumerate(R):
            t = time.time()
            for i, v in zip(ids, r): d.goal(i, int(v))
            d.goal(pinza, int(g))
            if k % 3 == 0: publicar(d, fase)
            if k % 5 == 0:
                for n in ARM + ["gripper"]:
                    c = confirmada(d.current_mA, IDS[n], 600); T = confirmada(d.temp, IDS[n], 58)
                    if c is not None: raise RuntimeError(f"sobrecorriente {n}: {c:.0f} mA")
                    if T is not None: raise RuntimeError(f"temperatura {n}: {T} C")
            time.sleep(max(0.0, 1.0 / HZ - (time.time() - t)))
        time.sleep(0.4); publicar(d, "llegada")
        for i in ids + [pinza]: d.setup(i, 20, 400, 400 if i != pinza else 250)
        print("temperaturas:", {n: d.temp(IDS[n]) for n in ARM})
        if soltar:
            for i in ids + [pinza]: d.torque_off(i)
            hold = False; print("En PARK. Par apagado.")
        else: print("Sosteniendo con par.")
    except BaseException as e:
        if hold:
            for i in ids + [pinza]:
                p = d.r2(i, 56)
                if p is not None:
                    try: d.goal(i, p)
                    except Exception: pass
        print("!!! DETENIDO:", repr(e), "-> SOSTENIDO donde esta" if hold else ""); raise SystemExit(1)


def comprobar_acceso(desde_partida):
    padre = os.getppid()
    otro = re.compile(rb"control/(jugar|pick_place_real|ruta|go_park|gestos)\.py$")
    juego_padre = False
    for archivo in Path("/proc").glob("[0-9]*/cmdline"):
        pid = int(archivo.parent.name)
        if pid == os.getpid():
            continue
        try:
            argumentos = archivo.read_bytes().split(b"\0")[:3]
        except OSError:
            continue
        coincidencia = next((a for a in argumentos if otro.search(a)), None)
        if not coincidencia:
            continue
        if desde_partida and pid == padre and coincidencia.endswith(b"jugar.py"):
            juego_padre = True
        else:
            raise SystemExit("Hay otro programa usando el robot. Cierra la partida antes de ejecutar un gesto manual.")
    if desde_partida and not juego_padre:
        raise SystemExit("El gesto integrado requiere ser llamado desde jugar.py.")


def main():
    ap = argparse.ArgumentParser(description="Gestos de Cherry_Bot")
    ap.add_argument("gesto", choices=["lista", "reposo", *DATOS])
    ap.add_argument("--go", action="store_true", help="mover el robot (sin esto solo comprueba)")
    ap.add_argument("--velocidad", type=float, default=0.3, help="0.1 a 1 (1 = como en los gifs); por defecto 0.3")
    ap.add_argument("--desde-partida", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if not 0.1 <= a.velocidad <= 1: ap.error("--velocidad entre 0.1 y 1")
    if a.gesto == "lista":
        for n, v in DATOS.items(): print(f"  {n:15s} termina en {'park' if v['final'] == 'park' else 'park con la muneca hacia ' + v['final']}")
        return
    cfg = load_config(); cal = json.loads(CAL.read_text())
    q_park = np.degrees(to_model({**PARK, "gripper": 3900}, cfg, cal)[:5])
    if not a.go:
        if a.gesto == "reposo": print("COMPROBACION: 'reposo' solo gira la muneca hasta park. Anade --go."); return
        m = trayectoria(a.gesto, q_park, 0.35, a.velocidad); a_raw(m, cfg, cal); comprobar(m, cfg, cal)
        print("COMPROBACION (sin mover). Anade --go para ejecutar."); return
    comprobar_acceso(a.desde_partida)
    d = Driver(cfg["real_robot"]["port"])
    try:
        r0 = leer(d); g0 = d.r2(IDS["gripper"], 56)
        if r0 is None or g0 is None: raise SystemExit("lectura de encoders incompleta; reintenta")
        q0 = np.degrees(to_model({**dict(zip(ARM, r0)), "gripper": g0}, cfg, cal)[:5])
        f0 = float(np.clip((G_REF - g0) * 2 * np.pi / 4096 / GMAX, 0, 1))
        if a.gesto == "reposo":
            if not en_park(r0, margen_muneca=True): raise SystemExit("el brazo no esta apoyado en park: usa  ./py.sh control/go_park.py --go --release")
            n = int(HZ * 3); fin = np.array([PARK[k] for k in ARM], float)
            mover(d, [(np.round(np.array(r0) + (fin - r0) * (k / n)), g0) for k in range(1, n + 1)], True, "reposo")
            ESTADO_GESTO.unlink(missing_ok=True)
            return
        if not en_park(r0): raise SystemExit("el brazo no esta en PARK: usa 'reposo --go' o  ./py.sh control/go_park.py --go --release")
        m = trayectoria(a.gesto, q0, f0, a.velocidad); R = a_raw(m, cfg, cal); comprobar(m, cfg, cal)
        escribir_json(ESTADO_GESTO, {"estado": "en_curso", "gesto": a.gesto})
        final_park = DATOS[a.gesto]["final"] == "park"
        mover(d, R, final_park and not a.desde_partida, "gesto " + a.gesto)
        if final_park:
            ESTADO_GESTO.unlink(missing_ok=True)
        else:
            escribir_json(ESTADO_GESTO, {"estado": "reposo_pendiente", "gesto": a.gesto})
            print("Para volver al reposo normal: ./py.sh control/gestos.py reposo --go")
    finally: d.close()


if __name__ == "__main__": main()
