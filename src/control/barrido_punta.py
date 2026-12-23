#!/usr/bin/env python3
"""BARRIDO de calibracion de la punta SIN PIEZA con el ChArUco pegado en el tablero: por cada casilla aparca, hace hover+descenso (pads abiertos a altura de agarre, para ANTES de cerrar), captura la camara de muneca,
mide el error TCP-centro de la casilla (camera_calib/analizar_punta.py) y actualiza su parche: nuevo = usado - error. La inclinacion se corrige en la direccion radial de CADA casilla (la herramienta solo inclina en el plano radial).
  ./py.sh control/barrido_punta.py a8 d8 h8 ... --fija reports/calib_punta/fija_con_charuco.jpg [--go] [--gain 1.0]       (sin --go solo simula cada casilla)"""
import sys, json, re, subprocess, time, argparse
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; PATCH = ROOT / "reports/phase5_handeye/comp_destino_vs.json"; OUTD = ROOT / "reports/calib_punta"
ap = argparse.ArgumentParser(); ap.add_argument("squares", nargs="+"); ap.add_argument("--fija", required=True); ap.add_argument("--go", action="store_true"); ap.add_argument("--gain", type=float, default=1.0); ap.add_argument("--max_corr_mm", type=float, default=25.0); ap.add_argument("--no_park", action="store_true"); ap.add_argument("--metodo", choices=["charuco", "tablero"], default="charuco"); ap.add_argument("--aplicar", action="store_true", help="con --metodo tablero: aplicar la correccion al parche (por defecto solo mide)"); a = ap.parse_args()
BASE = ["--piece", "pawn", "--extra_hover_mm", "28", "--comp_map", "--open_margin_mm", "8", "--closing", "tangential", "--speed", "0.6", "--transport_speed", "0.3", "--via_radius_mm", "170", "--hz", "30", "--min_clear_grasp_mm", "2.0", "--max_rate", "0.55",
        "--lead_stop_deg", "14", "--settle_s", "0.4", "--use_patches", "--grasp_z_mm", "26.3", "--joint_descent_r_mm", "1", "--allow_any_start", "--stop_before_close"]
sys.path.insert(0, str(ROOT / "control")); from so101_kin import load_config; import pick_place_real as P
board = P.Board(load_config(), "black"); log = open(ROOT / "reports/barrido_punta_log.txt", "a"); OUTD.mkdir(exist_ok=True)
def run(cmd): p = subprocess.run([str(ROOT / "py.sh"), *cmd], cwd=ROOT, capture_output=True, text=True); out = p.stdout + "\n" + p.stderr; log.write(f"\n$ {' '.join(cmd)}\n{out}\n"); log.flush(); return p.returncode, out
for sq in a.squares:
    j = json.load(open(PATCH)); patch = np.array(j[sq], float); cx, cy = patch.tolist()
    rc, out, hov_ok, ext_ok = 1, "", None, []
    for hov in ("28", "20", "12", "4", "-10", "-20"):                                                  # busca el hover MAS ALTO posible (como campana.py); cerca de la base hace falta bajarlo
        for ext in ([], ["--separate_tilts"]):
            b = [x for x in BASE]; b[b.index("--extra_hover_mm") + 1] = hov
            rc, out = run(["control/pick_place_real.py", sq, sq, *b, "--comp_src", str(cx), str(cy), *ext])                  # simulacion (sin --go)
            if rc == 0 and "SIMULACION OK" in out: hov_ok, ext_ok = hov, ext; break
        if hov_ok is not None: break
    if hov_ok is not None and a.go:
        b = [x for x in BASE]; b[b.index("--extra_hover_mm") + 1] = hov_ok; rc, out = run(["control/pick_place_real.py", sq, sq, *b, "--comp_src", str(cx), str(cy), *ext_ok, "--go"])
    m = re.search(r"inclinacion (\d+) deg", out)
    if rc != 0 or "SIMULACION OK" not in out and a.go is False: print(f"{sq}: simulacion NO valida ({out.strip().splitlines()[-1][:100]}); omito"); continue
    if not a.go: print(f"{sq}: simulacion OK, inclinacion {m and m.group(1)} deg, hover {hov_ok} mm{' +separate_tilts' if ext_ok else ''}, parche {patch}"); continue
    if rc != 0 or "COMPLETADAS" not in out: print(f"{sq}: la ejecucion fallo/paro ({out.strip().splitlines()[-1][:120]}). Sigo SOLO si es seguro: paro el barrido."); sys.exit(1)
    tilt = float(m.group(1)); import shutil; shutil.copy(ROOT / "reports/phase5_handeye/antes_de_cerrar_muneca.jpg", OUTD / f"{sq}.jpg")
    if not a.no_park: run(["control/go_park.py", "--go"])
    if a.metodo == "charuco": rc2, o2 = run(["camera_calib/analizar_punta.py", "--fija", a.fija, f"{sq}:{tilt:g}:{cx}:{cy}"]); mm = re.search(rf"{sq}: ERROR TCP-centro \(mundo\) eX=([+-][\d.]+) eY=([+-][\d.]+)", o2)
    else: rc2, o2 = run(["camera_calib/medir_punta_robusto.py", sq, f"{tilt:g}", str(OUTD / f"{sq}.jpg"), "--out", str(OUTD / f"{sq}_tablero.jpg")]); mm = re.search(rf"{sq}: ERROR TCP-centro \(mundo\) eX=([+-][\d.]+) eY=([+-][\d.]+)", o2)
    if not mm: print(f"{sq}: no pude medir la punta ({o2.strip().splitlines()[-1][:120]})"); continue
    e = np.array([float(mm.group(1)), float(mm.group(2))])                       # error del TCP respecto al centro de las 4 esquinas, con la inclinacion corregida en la direccion radial de la casilla
    corr = a.gain * e
    if a.metodo == "tablero" and not a.aplicar: print(f"{sq}: [tablero] inclinacion {tilt:g} deg | error del TCP (X,Y) = ({e[0]:+.1f}, {e[1]:+.1f}) mm | parche actual {patch.tolist()} (no se modifica)", flush=True); continue
    if np.linalg.norm(corr) > a.max_corr_mm: print(f"{sq}: correccion {np.round(corr,1)} mm > {a.max_corr_mm:g}: NO la aplico (revisar la foto reports/calib_punta/{sq}.jpg)"); continue
    nuevo = (patch - corr).round(1).tolist(); j = json.load(open(PATCH)); j.setdefault("historial_" + sq, []).append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), origen="barrido ChArUco", usado=patch.tolist(), error_tcp=e.round(1).tolist(), inclinacion=tilt, nuevo=nuevo)); j[sq] = nuevo
    json.dump(j, open(PATCH, "w"), indent=1, ensure_ascii=False); print(f"{sq}: inclinacion {tilt:g} deg | error del TCP (X,Y) = ({e[0]:+.1f}, {e[1]:+.1f}) mm | parche {patch.tolist()} -> {nuevo}", flush=True)
