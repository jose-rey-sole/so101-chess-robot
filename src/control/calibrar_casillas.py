#!/usr/bin/env python3
"""PASADA DE CALIBRACION POR CASILLA (lazo EXTERNO, lento y objetivo): aprende la compensacion de cada casilla midiendo con la camara FIJA donde queda el peon. El servo visual de la camara de muneca
es el lazo INTERNO (ajuste fino del agarre, +-1-3 mm); esto corrige el error SISTEMATICO que el servo no debe tener que descubrir.
Usa un HUB (casilla con parche ya bueno, p.ej. h1): para cada casilla X lleva el peon HUB -> X (se mide el error del destino y se corrige el parche de X: ganancia 1.0 si el error > 4 mm, si no 0.8)
y lo devuelve X -> HUB (con el parche ya mejorado; ademas verifica el hub). Repite hasta |error| < --tol_mm o --max_iter.
  ./py.sh control/calibrar_casillas.py h1 a7 a6 --tol_mm 1.5"""
import argparse, csv, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

def mover(src, dst):
    p = subprocess.run([str(ROOT / "py.sh"), "control/campana.py", src, dst, "--no_stop_err"], cwd=ROOT, capture_output=True, text=True); out = p.stdout
    m = re.search(rf"\[{src}->{dst}\] tilt .*? \| error ([\d.]+) mm \(dx ([+-][\d.]+), dy ([+-][\d.]+)\)", out)
    return p.returncode, out.strip(), (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("hub"); ap.add_argument("squares", nargs="+"); ap.add_argument("--tol_mm", type=float, default=1.5); ap.add_argument("--max_iter", type=int, default=3); a = ap.parse_args()
    rep = ROOT / "reports"; f = open(rep / "calibracion_casillas.csv", "a", newline=""); w = csv.writer(f)
    for X in a.squares:
        print(f"=== casilla {X} (hub {a.hub}) ===", flush=True)
        for it in range(1, a.max_iter + 1):
            rc, out, e = mover(a.hub, X)
            w.writerow([time.strftime("%H:%M:%S"), X, it, "hub->X", rc, e and e[0], e and e[1], e and e[2]]); f.flush()
            print(f"  iter {it}: {a.hub}->{X}: {out.splitlines()[-1] if out else 'sin salida'}", flush=True)
            if rc != 0 and e is None: print(f"  PARADO en {X}: {out.splitlines()[-1] if out else ''}"); sys.exit(1)
            rc2, out2, e2 = mover(X, a.hub)                                                     # de vuelta al hub: verifica el hub y deja el peon listo para la siguiente iteracion
            w.writerow([time.strftime("%H:%M:%S"), X, it, "X->hub", rc2, e2 and e2[0], e2 and e2[1], e2 and e2[2]]); f.flush()
            print(f"  iter {it}: {X}->{a.hub}: {out2.splitlines()[-1] if out2 else 'sin salida'}", flush=True)
            if rc2 != 0 and e2 is None: print(f"  PARADO volviendo al hub: {out2.splitlines()[-1] if out2 else ''}"); sys.exit(2)
            if e is not None and e[0] < a.tol_mm: print(f"  {X}: CALIBRADA (error {e[0]:.1f} mm)", flush=True); break
        else: print(f"  {X}: no llego a {a.tol_mm} mm en {a.max_iter} iteraciones", flush=True)

if __name__ == "__main__": main()
