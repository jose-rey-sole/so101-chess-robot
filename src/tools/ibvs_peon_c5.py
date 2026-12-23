"""Prueba local de IBVS en c5. Solo realiza pasos XY elevados con --go."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("control", "camera_calib")]
from ibvs_peon import ajustar_jacobiano, cargar_modelo, error_visual_mm, medir_peon
from mirror_raw_readonly import CAL, IDS, to_model
from random_squares import Driver
from servo_hibrido import foto
from so101_kin import SO101Kin, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--modelo", type=Path, help="Reutiliza una calibración ya verificada")
    args = parser.parse_args()
    cfg = load_config()
    kin = SO101Kin(cfg=cfg)
    cal = json.loads(CAL.read_text())
    out = ROOT / "reports" / "centrado" / time.strftime("ibvs_c5_%Y%m%d_%H%M%S")
    out.mkdir()
    print(f"Registro: {out}", flush=True)

    def estado():
        bus = Driver(cfg["real_robot"]["port"])
        try:
            raw = {nombre: bus.r2(servo, 56) for nombre, servo in IDS.items()}
        finally:
            bus.close()
        if any(valor is None for valor in raw.values()):
            raise RuntimeError("Falta lectura de encoders")
        p, rot = kin.fk(to_model(raw, cfg, cal)[:5])
        tcp = p * 1000
        if not 74 <= tcp[2] <= 83 or np.linalg.norm(tcp[:2] - [36.5, 199.4]) > 8:
            raise RuntimeError(f"Fuera de la zona elevada de c5: {tcp.tolist()}")
        if abs(raw["gripper"] - 2696) > 25:
            raise RuntimeError("La apertura de la pinza no coincide con la referencia de c5")
        return tcp, rot

    def observar(nombre, cerca, referencia=None):
        tcp, rot = estado()
        if referencia is not None:
            if abs(tcp[2] - referencia["tcp_mm"][2]) > 2:
                raise RuntimeError("El TCP se sale de la altura de calibración visual")
            R0 = np.asarray(referencia["rotacion"])
            angulo = np.degrees(np.arccos(np.clip((np.trace(R0.T @ rot)-1)/2, -1, 1)))
            if angulo > 2:
                raise RuntimeError("Orientación fuera de la calibración visual")
        ult = None
        medidas = []
        for _ in range(15):
            im, jpg = foto("wrist")
            if jpg == ult:
                time.sleep(.12)
                continue
            ult = jpg
            med = medir_peon(im, cerca)
            if med is not None:
                medidas.append((*med[0], med[1]))
                if len(medidas) >= 3:
                    break
            time.sleep(.12)
        if len(medidas) < 3 or np.max(np.ptp(np.asarray(medidas)[:, :2], axis=0)) > 4:
            raise RuntimeError("La cámara no ofrece tres medidas coherentes de un peón aislado")
        tcp_final, _ = estado()
        if np.linalg.norm(tcp_final - tcp) > .8:
            raise RuntimeError("El brazo se movió durante la medida")
        u, v, area = np.median(medidas, axis=0)
        if referencia is not None and not .70 <= area / referencia["area"] <= 1.35:
            raise RuntimeError("El área del peón difiere de la referencia")
        (out / f"{nombre}.jpg").write_bytes(jpg)
        dato = {"tcp_mm": tcp_final.tolist(), "rotacion": rot.tolist(), "uv": [u, v], "area": area}
        print(f"{nombre}: TCP {tcp_final.round(2).tolist()} mm | imagen {[round(u,1), round(v,1)]} px", flush=True)
        return dato

    def mover(delta):
        if np.linalg.norm(delta) > 3.8:
            raise ValueError("Paso de IBVS demasiado largo")
        subprocess.run([
            str(ROOT / "py.sh"), str(ROOT / "tools/corregir_xy_inspeccion.py"),
            "--dx_mm", str(delta[0]), "--dy_mm", str(delta[1]), "--elevado", "--go",
        ], cwd=ROOT, check=True)
        time.sleep(.25)

    if args.modelo:
        referencia, J = cargar_modelo(args.modelo, "c5")
    else:
        referencia = observar("referencia", [550, 445])
        if not args.go:
            return
        mover([2.5, 0])
        x = observar("cal_x", referencia["uv"], referencia)
        mover([-2.5, 2.5])
        y = observar("cal_y", referencia["uv"], referencia)
        J = ajustar_jacobiano(referencia, [x, y])
        mover([-2.2, -1.2])
        prueba = observar("validacion_independiente", referencia["uv"], referencia)
        predicho = J @ (np.asarray(prueba["tcp_mm"][:2]) - referencia["tcp_mm"][:2])
        residual_px = np.asarray(prueba["uv"]) - referencia["uv"] - predicho
        residual_mm = float(np.linalg.norm(np.linalg.solve(J, residual_px)))
        if residual_mm > 1.5:
            raise RuntimeError(f"Validación independiente fuera de tolerancia: {residual_mm:.2f} mm")
        modelo = {"referencia": referencia, "muestras": [x, y], "jacobiano_px_mm": J.tolist(),
                  "validacion_independiente_mm": residual_mm, "casilla": "c5"}
        (out / "modelo.json").write_text(json.dumps(modelo, indent=2))
        print(f"Jacobiano validado en un paso independiente: residual {residual_mm:.2f} mm", flush=True)

    total = 0.
    for i in range(5):
        dato = observar(f"ibvs_{i}", referencia["uv"], referencia)
        error = error_visual_mm(J, dato["uv"], referencia["uv"])
        norma = float(np.linalg.norm(error))
        print(f"Error visual estimado {norma:.2f} mm", flush=True)
        if norma <= .9:
            (out / "resultado.json").write_text(json.dumps(dict(convergido=True, pasos=i,
                                                               residual_visual_mm=norma, final=dato), indent=2))
            return
        if not args.go:
            return
        if norma > 4 or i == 4:
            raise RuntimeError("El IBVS no converge dentro de la ventana validada")
        paso = error * min(.9, 2.2 / norma)
        total += np.linalg.norm(paso)
        if total > 6:
            raise RuntimeError("El IBVS excede el recorrido máximo")
        mover(paso)


if __name__ == "__main__":
    main()
