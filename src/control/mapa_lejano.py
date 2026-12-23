#!/usr/bin/env python3
"""MAPA EN SIMULACION (NO mueve el robot): para cada pieza y casilla de origen, busca la configuracion que usaria campana.py y anota inclinacion y altura del traslado.
  ./py.sh control/mapa_lejano.py [--filas 12] [--avance 3]      -> reports/mapa_lejano/mapa.json y resumen.txt
'base' = altura estimada de la base de la pieza sobre el tablero en el traslado = altura minima del TCP en el traslado - altura de agarre (sin descontar la inclinacion: es optimista)."""
import argparse, io, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control"))
import campana as C

PIEZAS = ("pawn", "rook", "knight", "bishop", "queen", "king"); HOVERS = ("28", "20", "12", "6", "0", "-6", "-12", "-20", "-26")


class Capturado(Exception): pass


def candidatos(src, dst, pieza):
    """los argumentos de pick_place_real que probaria campana.py (se interceptan sin ejecutarlos)"""
    got = []
    def fake(c, log, n_par=16): got.extend(c); raise Capturado()
    C.buscar_paralelo = fake; sys.argv = ["campana.py", src, dst, "--pieza", pieza, "--rapido", "--negras", "--vecinos", "--color_pieza", "N", "--mejorado", "--solo_simular"]
    try: C.main()
    except Capturado: pass
    base = got[0]; out = []
    for hov in HOVERS:                                                       # se amplian todas las alturas de hover tambien para el peon
        for sep in (False, True):
            b = [x for x in base if x != "--separate_tilts"]; b[b.index("--extra_hover_mm") + 1] = hov
            if sep: b.insert(b.index("--pose"), "--separate_tilts")
            out.append(b)
    return out


def extraer(o, args):
    t = re.search(r"inclinacion (\d+) deg, z agarre ([\d.]+) mm, hover (\d+) mm", o); z = re.search(r"altura min en transporte (\d+) mm", o)
    if not t or not z: return None
    return dict(tilt=int(t.group(1)), hover=int(t.group(3)), z_transporte=int(z.group(1)), base=round(int(z.group(1)) - float(t.group(2))), extra_hover=args[args.index("--extra_hover_mm") + 1], separate="--separate_tilts" in args)


BUSCAR = C.buscar_paralelo


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--filas", default="12"); ap.add_argument("--avance", type=int, default=3); ap.add_argument("--columnas", default="abcdefgh"); a = ap.parse_args()
    pose = json.loads((ROOT.parent / "configs/park_pose.json").read_text())["raw"]; pose = {**pose, "gripper": 2750}
    C.leer_pose = lambda: pose                                               # pose park: no se abre el puerto serie
    out = ROOT / "reports/mapa_lejano"; out.mkdir(parents=True, exist_ok=True); res = {}
    casos = [(f"{c}{r}", f"{c}{int(r) + a.avance}", p) for p in PIEZAS for r in a.filas for c in a.columnas]
    f = out / "mapa.json"; J = json.load(open(f)) if f.exists() else []; hechos = {(x["src"], x["dst"], x["pieza"]) for x in J}
    trabajos = [(k, candidatos(*k)) for k in casos if k not in hechos]; print(f"{len(trabajos)} casos pendientes de {len(casos)}", flush=True)
    def caso(t):                                                             # la PRIMERA configuracion valida en orden de preferencia (la que elige el juego); se para ahi
        k, cands = t; i, salida = BUSCAR(cands, io.StringIO(), n_par=8); return k, None if i is None else extraer(salida, cands[i])
    with ThreadPoolExecutor(4) as ex:
        for k, r in ex.map(caso, trabajos):
            print(f"{k[2]:7s} {k[0]}->{k[1]}: " + (f"incl {r['tilt']} base {r['base']}" if r else "NO LLEGA"), flush=True)
            J.append(dict(src=k[0], dst=k[1], pieza=k[2], juego=r)); json.dump(J, open(f, "w"))


if __name__ == "__main__": main()
