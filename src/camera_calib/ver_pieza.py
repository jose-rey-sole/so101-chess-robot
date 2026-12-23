#!/usr/bin/env python3
"""Comprobacion previa a una jugada con la camara fija, para piezas de CUALQUIER color (resta de fondo): hay pieza en el ORIGEN (y esta cerca del centro), el DESTINO esta vacio y que piezas hay alrededor.
Imprime una linea compatible con medir_destino ('<casilla>: ... dx=.. mm, dy=.. mm') para que campana.py use la posicion real de la pieza.
  ./py.sh camera_calib/ver_pieza.py ORIGEN [--destino DESTINO]        codigo de salida: 0 ok, 1 no hay pieza en el origen, 2 el destino esta ocupado"""
import sys, argparse, subprocess
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
from ocupacion import detectar_piezas, fetch, LAT
from verificar_fija import centers

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("origen"); ap.add_argument("--destino"); a = ap.parse_args()
    img = fetch(); piezas, _, _ = detectar_piezas(img); C, _ = centers(np.load(LAT)); por_casilla = {p["casilla"]: p for p in piezas}
    print("piezas en el tablero:", ", ".join(f"{p['casilla']}({'B' if p['color']=='blanca' else 'N'})" for p in piezas) or "ninguna")
    if a.destino and a.destino in por_casilla: print(f"{a.destino}: DESTINO OCUPADO por una pieza {por_casilla[a.destino]['color']}"); sys.exit(2)
    p = por_casilla.get(a.origen)
    if p is None: print(f"{a.origen}: NO VEO NINGUNA PIEZA en el origen (sin pieza segun la resta de fondo)"); sys.exit(1)
    if p["color"] == "blanca":                                                                          # blanca: medida precisa de la base (circulo) si se puede
        r = subprocess.run([str(ROOT / "py.sh"), "camera_calib/medir_destino.py", a.origen, "--out", str(ROOT / "reports/phase5_handeye/medir_destino_ultima.jpg")], cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0 and "ERROR de la pieza" in r.stdout: print(r.stdout.strip().splitlines()[-1]); return
    sq = (a.origen[0], int(a.origen[1])); c = np.array(C[sq]); u, v = p["centro_px"]; Hi = np.linalg.inv(centers(np.load(LAT))[1]); q = lambda xy: (lambda w: w[:2] / w[2])(Hi @ np.array([xy[0], xy[1], 1.0])); dc = q((u, v)) - q(c); d = np.array([dc[0] * 33.0, dc[1] * 28.0])                       # centroide del blob frente al centro de la red (aprox. +-3-5 mm: paralaje de la cabeza)
    print(f"{a.origen}: pieza {p['color']} [aprox. por resta de fondo] centro {np.round(c)} px | centroide {np.round([u, v])} px | ERROR de la pieza respecto al centro: dx={-d[0]:+.1f} mm, dy={d[1]:+.1f} mm (|{np.hypot(*d):.1f}| mm)")

if __name__ == "__main__": main()
