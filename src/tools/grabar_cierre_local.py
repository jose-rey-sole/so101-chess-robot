"""Registra un cierre suave y vuelve a abrir la pinza sin mandar órdenes al brazo."""
import argparse
import csv
import json
from pathlib import Path
import sys
from threading import Event, Thread
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / donde) for donde in ("control", "camera_calib")]
from chess_board import Board
from mirror_raw_readonly import ARM, CAL, IDS, to_model
from pick_place_real import GRIP_ACC, GRIP_SPEED_CLOSE, GRIP_TQ_CLOSE, GRIP_SPEED, GRIP_TQ, g_to_raw
from random_squares import Driver
from servo_hibrido import foto
from so101_kin import SO101Kin, load_config

PRUEBAS = {
    "torre": {"casilla": "d4", "z": 33.9, "raw": 2388, "gap": 12.4},
    "caballo": {"casilla": "f4", "z": 39.1, "raw": 2374, "gap": 12.6},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pieza", choices=PRUEBAS)
    parser.add_argument("carpeta", type=Path)
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--altura_tcp_mm", type=float, choices=[34.5], help="altura candidata del caballo")
    args = parser.parse_args()
    prueba = PRUEBAS[args.pieza].copy()
    if args.altura_tcp_mm is not None:
        if args.pieza != "caballo":
            parser.error("la altura candidata es solo para el caballo")
        prueba["z"] = args.altura_tcp_mm
    cfg = load_config()
    kin = SO101Kin(cfg=cfg)
    cal = json.loads(CAL.read_text())
    board = Board(cfg, cfg["real_robot"]["plays"])
    centro = board.square_center(prueba["casilla"]) * 1000
    centro += [-13., -11.6, prueba["z"] - centro[2]]
    bus = Driver(cfg["real_robot"]["port"])
    servo = IDS["gripper"]
    stop = Event()
    escena_cambio = Event()
    ultimo = {}
    threads = []
    t0 = time.monotonic()

    def pose():
        raw = {n: bus.r2(i, 56) for n, i in IDS.items()}
        if any(v is None for v in raw.values()):
            raise RuntimeError("Falta lectura de encoders")
        p, _ = kin.fk(to_model(raw, cfg, cal)[:5])
        return p * 1000, raw["gripper"]

    def guard():
        temp, current = bus.temp(servo), bus.current_mA(servo)
        if temp is None or current is None:
            raise RuntimeError("Sin telemetría de pinza")
        if temp > 58 and all((v is None or v > 58) for v in [bus.temp(servo) for _ in range(3)]):
            raise RuntimeError(f"Temperatura confirmada fuera de límite: {temp}")
        if current > 450 and all((v is None or v > 450) for v in [bus.current_mA(servo) for _ in range(3)]):
            raise RuntimeError(f"Corriente confirmada fuera de límite: {current}")
        return temp, current

    def grabar(camara):
        prev = None
        fondo = None
        carpeta = args.carpeta / camara
        carpeta.mkdir()
        with (args.carpeta / f"{camara}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["archivo", "t_desde_inicio_s"])
            i = 0
            while not stop.is_set():
                try:
                    imagen, jpeg = foto(camara)
                    ahora = time.monotonic()
                    if jpeg != prev:
                        if camara == "fixed":
                            vista = cv2.resize(imagen, (480, 270)).astype(np.int16)
                            if fondo is None:
                                fondo = vista
                            else:
                                diferencia = (np.max(np.abs(vista - fondo), axis=2) > 45).astype(np.uint8)
                                mascara = cv2.morphologyEx(diferencia, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                                _, _, stats, _ = cv2.connectedComponentsWithStats(mascara)
                                if max(stats[1:, 4], default=0) > 900:
                                    escena_cambio.set()
                        nombre = f"{i:04d}.jpg"
                        (carpeta / nombre).write_bytes(jpeg)
                        writer.writerow([nombre, ahora - t0])
                        f.flush()
                        ultimo[camara] = ahora
                        i += 1
                        prev = jpeg
                except (OSError, RuntimeError):
                    pass
                stop.wait(.07)

    try:
        p0, inicio = pose()
        if np.linalg.norm(p0 - centro) > 3 or abs(inicio - prueba["raw"]) > 45:
            raise RuntimeError(f"Pose o apertura no coincide con la inspección en {prueba['casilla']}: {p0}, {inicio}")
        if any(bus.r1(IDS[n], 40) != 1 for n in (*ARM, "gripper")):
            raise RuntimeError("El brazo y la pinza deben estar sosteniendo con torque")
        guard()
        if not args.go:
            print(f"Pose confirmada para {args.pieza} en {prueba['casilla']}: {p0}, pinza {inicio}")
            return

        args.carpeta.mkdir(parents=True)
        for camara in ("wrist", "fixed"):
            hilo = Thread(target=grabar, args=(camara,))
            hilo.start()
            threads.append(hilo)
        time.sleep(1.)
        if set(ultimo) != {"wrist", "fixed"} or escena_cambio.is_set():
            raise RuntimeError("Las dos cámaras deben mostrar una escena estable antes de cerrar")

        destino = g_to_raw((prueba["gap"] - .8) / 14.4)
        eventos = {"casilla": prueba["casilla"], "tcp_mm_antes": p0.tolist(), "tcp_z_objetivo_mm": prueba["z"]}
        with (args.carpeta / "telemetria.csv").open("w", newline="") as f:
            csvlog = csv.writer(f)
            csvlog.writerow(["t_s", "fase", "raw_gripper", "x_mm", "y_mm", "z_mm", "temp", "corriente_mA"])

            def muestra(fase):
                p, raw = pose()
                if escena_cambio.is_set() or any(time.monotonic() - t > 1.3 for t in ultimo.values()):
                    bus.goal(servo, raw)
                    raise RuntimeError("Movimiento externo o pérdida de cámara: pinza detenida")
                temp, ma = guard()
                csvlog.writerow([time.monotonic() - t0, fase, raw, *p, temp, ma])
                f.flush()
                return p, raw

            bus.setup(servo, GRIP_ACC, GRIP_SPEED_CLOSE, GRIP_TQ_CLOSE)
            eventos["inicio_cierre_s"] = time.monotonic() - t0
            bus.goal(servo, destino)
            limite = time.monotonic() + max(8., 1.4 * abs(destino - inicio) / GRIP_SPEED_CLOSE + 1.)
            ultimo_raw = None
            quieto = 0
            contacto = False
            while time.monotonic() < limite:
                p, raw = muestra("cerrar")
                if np.linalg.norm(p - p0) > 2.5:
                    bus.goal(servo, raw)
                    raise RuntimeError("Cambió la pose del brazo: pinza detenida")
                if abs(raw - destino) < 15:
                    break
                quieto = quieto + 1 if ultimo_raw is not None and abs(raw - ultimo_raw) < 2 and raw - inicio > 40 else 0
                if quieto >= 8:
                    contacto = True
                    break
                ultimo_raw = raw
                time.sleep(.08)
            eventos["fin_cierre_s"] = time.monotonic() - t0
            eventos["raw_fin_cierre"] = raw
            eventos["contacto_estable"] = contacto
            time.sleep(.45)
            bus.setup(servo, GRIP_ACC, GRIP_SPEED, GRIP_TQ)
            eventos["inicio_apertura_s"] = time.monotonic() - t0
            bus.goal(servo, inicio)
            for _ in range(110):
                _, raw = muestra("abrir")
                if abs(raw - inicio) < 15:
                    break
                time.sleep(.08)
            else:
                raise RuntimeError("La pinza no volvió a la apertura inicial")
            eventos["fin_apertura_s"] = time.monotonic() - t0
            time.sleep(.45)
        (args.carpeta / "eventos.json").write_text(json.dumps(eventos, indent=2))
        print(eventos, flush=True)
    finally:
        stop.set()
        for hilo in threads:
            hilo.join(timeout=2)
        bus.close()


if __name__ == "__main__":
    main()
