#!/usr/bin/env python3
"""Mapeo cuentas-del-servo <-> angulo del piñon del modelo para el gripper Robonine (offline, no toca el robot).

Modelo MuJoCo: g = angulo del piñon (rad); g=0 es 'cerrado' con 0.8 mm entre pads; abierto = 5.555 rad (80.8 mm).
    separacion_pads_mm = 0.8 + 2*R*g,  R = 7.2 mm  (=> 14.4 mm/rad, 45.27 cuentas/mm)
Real (tus datos): las cuentas AUMENTAN al cerrar:  g = (raw0 - raw) * 2*pi/4096.

Uso:
  python calibrate_gripper.py --raw_open 442 --raw_touch 3954 --raw_limit 3900
  python calibrate_gripper.py ... --cal_min 442 --cal_max 3954          # mapa para config.yaml (normalizado de LeRobot)
  python calibrate_gripper.py ... --spacers "20:3048,40:2143"           # comprobar escala con calibres de ancho conocido (mm:raw)
"""
import argparse
import numpy as np

R_MM, GAP0_MM, G_MAX_MODEL = 7.2, 0.8, 5.5554
RPC = 2 * np.pi / 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_open", type=float, required=True)
    ap.add_argument("--raw_touch", type=float, required=True, help="cuentas con los pads tocandose")
    ap.add_argument("--raw_limit", type=float, required=True, help="limite operativo de cierre")
    ap.add_argument("--cal_min", type=float, help="range_min de la calibracion de LeRobot para el gripper")
    ap.add_argument("--cal_max", type=float, help="range_max de la calibracion de LeRobot para el gripper")
    ap.add_argument("--spacers", type=str, default="", help='"ancho_mm:raw,..." calibres entre pads')
    ap.add_argument("--open_margin", type=float, default=30, help="margen (cuentas) al tope de apertura")
    a = ap.parse_args()

    k = 2 * R_MM                                  # mm de separacion por rad
    raw0 = a.raw_touch - (GAP0_MM / k) / RPC      # cuentas en g=0 (el contacto esta en g = -0.8/k < 0)
    g = lambda raw: (raw0 - raw) * RPC
    gap = lambda gg: GAP0_MM + k * gg
    stroke = a.raw_touch - a.raw_open

    print(f"Recorrido real: {stroke:.0f} cuentas = {np.degrees(stroke*RPC):.1f} deg = {stroke*RPC:.3f} rad de piñon")
    print(f"Modelo        : {(G_MAX_MODEL + GAP0_MM/k)/RPC:.0f} cuentas (de contacto a apertura Fusion) = {G_MAX_MODEL + GAP0_MM/k:.3f} rad")
    print(f"g=0 (modelo 'cerrado') <-> raw {raw0:.1f}   (el contacto real esta {a.raw_touch-raw0:.1f} cuentas mas alla)")
    print(f"Apertura max real: g={g(a.raw_open):.3f} rad, separacion {gap(g(a.raw_open)):.1f} mm  (Fusion: {gap(G_MAX_MODEL):.1f} mm)")
    print(f"  -> {gap(G_MAX_MODEL)-gap(g(a.raw_open)):.1f} mm menos que Fusion: mide con calibre la separacion real a raw={a.raw_open:.0f};")
    print(f"     si da ~{gap(G_MAX_MODEL):.0f} mm el radio efectivo es mayor (escala), si da ~{gap(g(a.raw_open)):.0f} mm es solo un tope mas corto.")
    print(f"Limite de cierre {a.raw_limit:.0f}: g={g(a.raw_limit):.3f} rad, separacion {gap(g(a.raw_limit)):.2f} mm  (clamp minimo del gripper)")
    g_hi = g(a.raw_open + a.open_margin)
    print(f"Clamp maximo recomendado (margen {a.open_margin:.0f} cuentas): g<={g_hi:.3f} rad (raw {a.raw_open + a.open_margin:.0f})")
    print(f"open_cmd_rad actual 4.8 rad  <-> raw {raw0 - 4.8/RPC:.0f}  (separacion {gap(4.8):.1f} mm): "
          f"{'dentro' if 4.8 <= g_hi else 'FUERA'} del rango real")

    if a.cal_min is not None and a.cal_max is not None:
        g_at_min, g_at_max = g(a.cal_min), g(a.cal_max)
        print("\nSi LeRobot normaliza el gripper a 0..100 con range_min/max de la calibracion (drive_mode 0):")
        print(f"  norm 0 = raw {a.cal_min:.0f} ({'ABIERTO' if a.cal_min < a.cal_max and a.raw_open < a.raw_touch else 'CERRADO'}), "
              f"norm 100 = raw {a.cal_max:.0f}")
        print("  config.yaml -> real_robot.gripper:")
        print(f"    lerobot_range: [0.0, 100.0]\n    model_range_rad: [{g_at_min:.4f}, {g_at_max:.4f}]   # DECRECIENTE: 0=abierto, 100=cerrado")
        print("  (el config actual [0, 5.5554] asume 0=cerrado: INVERTIDO para tus cuentas)")

    if a.spacers:
        print("\nComprobacion de escala con calibres entre los pads:")
        pts = []
        for p in a.spacers.split(","):
            w, r = (float(x) for x in p.split(":"))
            pred = raw0 - (w - GAP0_MM) / k / RPC
            pts.append((w, r))
            print(f"  ancho {w:5.1f} mm: raw medido {r:7.1f}  predicho {pred:7.1f}  residuo {r-pred:+6.1f} cuentas ({(r-pred)/ (1/(k*RPC)):+.2f} mm)")
        if len(pts) >= 2:
            (w1, r1), (w2, r2) = pts[0], pts[-1]
            cpm = (r1 - r2) / (w2 - w1)
            print(f"  cuentas/mm medidas: {cpm:.2f}  (modelo {1/(k*RPC):.2f})  -> radio efectivo del piñon {R_MM*(1/(k*RPC))/cpm:.2f} mm")

    v = 600.0
    print(f"\nTiempos a {v:.0f} cuentas/s (sin rampa): carrera completa {stroke/v:.1f} s; "
          f"4.8 rad -> separacion de 25 mm: {((4.8 - (25 - GAP0_MM) / k) / RPC) / v:.1f} s")


if __name__ == "__main__":
    main()
