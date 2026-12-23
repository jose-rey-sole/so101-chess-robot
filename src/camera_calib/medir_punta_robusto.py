#!/usr/bin/env python3
"""Medida robusta del error de la punta con el propio tablero: 1) solo rectas amarillo/violeta; 2) si no hay >= 6 esquinas o la escala es invalida, anade el borde exterior del tablero (damero contra madera).
Imprime una unica linea 'ERROR TCP-centro (mundo) eX=.. eY=..' + metodo + calidad, y avisa si la estimacion LOCAL (4 rectas de la casilla) discrepa de la global > 1.5 mm.
  ./py.sh camera_calib/medir_punta_robusto.py CASILLA INCLINACION FOTO.jpg [--out overlay.jpg]"""
import sys, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sq, tilt, foto = sys.argv[1:4]; out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
def corre(extra): 
    cmd = [str(ROOT / "py.sh"), "camera_calib/medir_punta_tablero.py", sq, tilt, foto, *extra] + (["--out", out] if out else []); p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr
res = []
for nombre, extra in (("rectas amarillo/violeta", ["--no_borde"]), ("rectas amarillo/violeta, banda 45 px", ["--no_borde", "--band0", "45"]), ("rectas amarillo/violeta, banda 60 px", ["--no_borde", "--band0", "60"]), ("rectas + borde del tablero", [])):
    rc, o = corre(extra); m = re.search(rf"{sq}: ERROR TCP-centro \(mundo\) eX=([+-][\d.]+) eY=([+-][\d.]+)", o); q = re.search(rf"{sq}: calidad (.*)", o); loc = re.search(rf"{sq}: \[local.*?(DUDOSO.*|\(coincide\))", o)
    if m and q and q.group(1).startswith("ok"): print(f"{sq}: ERROR TCP-centro (mundo) eX={m.group(1)} eY={m.group(2)} mm | metodo: {nombre} | calidad ok | local {loc.group(1) if loc else 'no disponible'}"); sys.exit(0)
    res.append((nombre, q.group(1) if q else "no medible", (m.group(1), m.group(2)) if m else None))
print(f"{sq}: NO MEDIBLE con calidad suficiente -> " + " | ".join(f"{n}: {c}" + (f" (e={e[0]},{e[1]})" if e else "") for n, c, e in res)); sys.exit(2)
