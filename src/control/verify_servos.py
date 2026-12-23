#!/usr/bin/env python3
"""VERIFICACION DE SERVOS (SOLO LECTURA, torque apagado). Aisla el servo de la geometria del modelo.

  export PYTHONPATH=/dev/shm/so101-phase1-deps:/dev/shm/so101-phase0-deps
  python control/verify_servos.py --scale elbow_flex            # escala + linealidad + holgura con inclinometro
  python control/verify_servos.py --ready                       # cero de juntas 2-4 con el brazo NIVELADO en ready
  python control/verify_servos.py --selftest                    # prueba del analisis con datos sinteticos

--scale JUNTA: mueves SOLO esa junta a mano; el inclinometro del movil va pegado a la CARA PLANA del eslabon que se mueve
  (distal a la junta) y los eslabones anteriores se mantienen quietos. En cada punto: dejas quieto, escribes el angulo que marca el
  movil (grados, el signo que quieras pero SIEMPRE el mismo criterio) y pulsas ENTER. Secuencia por defecto: 0,90,0,90,0 =
  HORIZONTAL y VERTICAL (se logran con la gravedad/nivel; no hace falta clavar angulos intermedios). Repetir 0 y 90 mide la HOLGURA. Teoria del servo: 4095 cuentas/360 grados = 11.375 cuentas/grado.
  Resultado: pendiente real (escala), residuo de linealidad en grados, holgura en cuentas/grados.

--ready: pon el brazo en READY con el movil: brazo superior VERTICAL (0 deg respecto a la vertical), antebrazo HORIZONTAL (0 deg),
  muneca recta. Lee los raw y calcula el offset_rad de config.yaml para juntas 2-4 con la convencion actual:
  offset = q_ready_modelo - sign*deg_LeRobot(raw). Solo IMPRIME la propuesta.
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import load_config, HERE
from mirror_raw_readonly import Bus, IDS, ARM, CAL

THEORY = 4095 / 360.0
OUT = HERE / "reports/phase4_servos"
READY_Q = {"shoulder_lift": np.pi / 2, "elbow_flex": -np.pi / 2, "wrist_flex": 0.0}


def analyze(angles, raws, n_up=None):
    """-> dict(slope, intercept, rms_deg, backlash_counts). Ajusta raw = a*angulo + b; holgura = diferencia media entre barridos al mismo angulo."""
    A, R = np.asarray(angles, float), np.asarray(raws, float)
    a, b = np.polyfit(A, R, 1)
    res = (R - (a * A + b)) / abs(a)
    out = dict(slope=a, intercept=b, rms_deg=float(np.sqrt(np.mean(res ** 2))), ratio=abs(a) / THEORY)
    bl = []
    for ang in sorted(set(A.tolist())):
        idx = np.where(A == ang)[0]
        if len(idx) >= 2: bl.append(R[idx[-1]] - R[idx[0]])
    out["backlash_counts"] = float(np.mean(np.abs(bl))) if bl else None
    out["backlash_deg"] = out["backlash_counts"] / abs(a) if bl else None
    return out


def show(r):
    print(f"\n  pendiente = {r['slope']:+.3f} cuentas/grado   (teoria {THEORY:.3f}; razon real/teoria = {r['ratio']:.4f})")
    print(f"  residuo de linealidad = {r['rms_deg']:.2f} grados RMS")
    if r["backlash_counts"] is not None:
        print(f"  holgura/histeresis ida-vuelta = {r['backlash_counts']:.1f} cuentas = {r['backlash_deg']:.2f} grados")
    print("  lectura: razon fuera de 0.98-1.02 -> ESCALA mal; residuo > 1 grado -> no linealidad o mala medida; holgura > 1.5 grados -> JUEGO del reductor/montaje.")


def read_avg(bus, name, n=40):
    buf = []
    for _ in range(n):
        v = bus.r2(IDS[name], 56)
        if v is not None: buf.append(v)
        time.sleep(0.02)
    return float(np.mean(buf)), float(np.std(buf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=ARM)
    ap.add_argument("--ready", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--angles", type=float, nargs="+", default=[0, 90, 0, 90, 0])
    ap.add_argument("--port", default="/dev/ttyACM0")
    a = ap.parse_args()

    if a.selftest:
        rng = np.random.default_rng(1); ang = np.array(a.angles)
        up = np.arange(len(ang)) < 5
        raw = 2048 + 11.375 * 1.03 * ang + np.where(up, 0, -9.0) + rng.normal(0, 1.0, len(ang))   # escala +3 %, holgura 9 cuentas
        r = analyze(ang, raw); show(r)
        ok = abs(r["ratio"] - 1.03) < 0.01 and 6 < r["backlash_counts"] < 12
        print("SELFTEST:", "OK" if ok else "FALLO"); return

    cfg = load_config(); cal = json.loads(Path.home().joinpath(".cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json").read_text())
    bus = Bus(a.port); OUT.mkdir(parents=True, exist_ok=True)
    try:
        for n, i in IDS.items():
            t = bus.torque(i)
            if t != 0: raise SystemExit(f"{n}: torque activo ({t}). Apaga el torque (control/torque_off.py, sujetando el brazo).")
        if a.scale:
            name = a.scale; angles, raws = [], []
            print(f"Junta {name}. Mueve SOLO esta junta. Inclinometro en la cara plana del eslabon que se mueve.")
            for k, target in enumerate(a.angles):
                input(f"  punto {k+1}/{len(a.angles)}: lleva la junta cerca de {target:+.0f} grados, QUIETA, y pulsa ENTER... ")
                m, s = read_avg(bus, name)
                if s > 2: print(f"    AVISO: se movio ({s:.1f} cuentas). Repite este punto.")
                while True:
                    try: ang = float(input("    angulo que marca el movil (grados): ").replace(",", ".")); break
                    except ValueError: print("    escribe un numero")
                angles.append(ang); raws.append(m); print(f"    raw medio {m:.1f}")
            with open(OUT / f"scale_{name}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["angulo_movil_deg", "raw"]); [w.writerow([x, round(y, 1)]) for x, y in zip(angles, raws)]
            r = analyze(angles, raws); show(r); print(f"  guardado: {OUT / ('scale_' + name + '.csv')}")
        elif a.ready:
            input("Pon el brazo en READY NIVELADO (superior vertical, antebrazo horizontal, muneca recta), quieto. ENTER... ")
            jm = cfg["real_robot"]["joint_map"]; print("\n  junta           raw     offset_rad actual -> propuesto")
            for n in READY_Q:
                m, s = read_avg(bus, n)
                deg = (m - 2048) * 360 / 4096
                off = READY_Q[n] - jm[n]["sign"] * np.radians(deg)
                print(f"  {n:14s} {m:7.1f}  {jm[n]['offset_rad']:+.4f} -> {off:+.4f}   (desv. {s:.1f})")
            print("  Solo imprime: config.yaml NO se modifica.")
        else:
            print("Usa --scale JUNTA, --ready o --selftest")
    finally:
        bus.close()


if __name__ == "__main__":
    main()
