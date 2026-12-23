#!/usr/bin/env python3
"""CALIBRACION DEL CENTRADO (delante-atras + ajuste de lado) de las piezas NEGRAS, una tras otra, pasando por play y park.
  ./py.sh camera_calib/calib_todas.py --preparar            # solo SIMULA: elige las dos alturas de foto de cada pieza (no mueve)
  ./py.sh camera_calib/calib_todas.py                       # MUEVE EL ROBOT. Pide Enter antes de cada pieza
  ./py.sh camera_calib/calib_todas.py rook queen            # solo esas piezas
Por pieza: la pones en d4 -> el robot la lleva a d5 -> 3 fotos a dos alturas -> ajusta y activa (solo si el error maximo es < 1 mm)."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
import centrado as CE

PIEZAS = ["rook", "knight", "bishop", "queen", "king"]
NOMBRE = dict(pawn="PEON", rook="TORRE", knight="CABALLO", bishop="ALFIL", queen="DAMA", king="REY")
ALTURAS = ROOT / "reports/centrado/alturas_calib.json"; OFFS = "0,5,-5"; CANDIDATAS = [20, 12, 6, 0, -6, -12, -20, -26]


def py(args, timeout=600):
    p = subprocess.run([str(ROOT / "py.sh"), *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout); return p.returncode, p.stdout + "\n" + p.stderr


def jugada(pz, extra):
    return ["control/campana.py", "d4", "d5", "--pieza", pz, "--rapido", "--negras", "--vecinos", "--color_pieza", "N", "--mejorado", "--via_play", *extra]


def preparar(piezas):
    A = json.loads(ALTURAS.read_text()) if ALTURAS.exists() else {}
    for pz in piezas:
        rc, o = py(jugada(pz, ["--solo_simular"]))
        if "simulacion OK" not in o: print(f"{NOMBRE[pz]}: d4->d5 NO simula: {o.strip().splitlines()[-1][:150]}"); A.pop(pz, None); continue
        ok = []
        for h in CANDIDATAS:
            if ok and ok[0] - h < 10: continue                                  # las dos alturas, separadas
            rc, o = py(["camera_calib/calib_centrado.py", pz, "--radial", "--hover", str(h), "--offs", OFFS])
            if o.count(": ok") == 3: ok.append(h); print(f"{NOMBRE[pz]}: altura {h} valida", flush=True)
            if len(ok) == 2: break
        for d in (ROOT / "reports/centrado").glob(f"*_{pz}_N_h*_radial"):
            if not any(d.glob("*.jpg")): [f.unlink() for f in d.iterdir()]; d.rmdir()                       # carpetas vacias de la simulacion
        if ok: A[pz] = ok
        print(f"{NOMBRE[pz]}: " + (f"alturas {ok}" if ok else "NINGUNA altura valida"), flush=True)
        ALTURAS.write_text(json.dumps(A, indent=1))


def ajustar_lado(pz, carpetas):
    """actualiza el sesgo lateral de la pieza con las fotos nuevas (desfase lateral conocido por encoders)"""
    M = json.loads(CE.MODELO.read_text())
    if pz not in M["alturas_ref_mm"]: return
    res = []
    for c in carpetas:
        for f in json.loads((c / "datos.json").read_text())["vistas"]:
            r = CE.detectar(cv2.imread(str(c / f"{f['foto']}.jpg")), "N")
            if r is not None: res.append(CE.desfase_pieza(r["u"], f["tcp_mm"][2], f["lateral_encoders_mm"], pz))
    if len(res) < 4: print("  lado: pocas fotos validas, no cambio nada"); return
    m, disp = float(np.median(res)), float(np.std(res))
    if abs(m) > 3 or disp > 1: print(f"  lado: sesgo {m:+.2f} mm con dispersion {disp:.2f}: dudoso, no cambio nada"); return
    antes = M.setdefault("sesgo_mm", {}).get(pz, 0.0); M["sesgo_mm"][pz] = antes + m; CE.MODELO.write_text(json.dumps(M, indent=1))
    print(f"  lado: sesgo {antes:+.2f} -> {antes + m:+.2f} mm (dispersion {disp:.2f})")


def calibrar(piezas):
    A = json.loads(ALTURAS.read_text()); resumen = {}
    for pz in piezas:
        if pz not in A or len(A[pz]) < 1: resumen[pz] = "sin alturas validas (ejecuta --preparar)"; continue
        r = input(f"\n=== {NOMBRE[pz]} negro: ponlo en d4 (resto del tablero VACIO), mano en la alimentacion y pulsa Enter  [s = saltar, q = salir]: ").strip().lower()
        if r == "q": break
        if r == "s": resumen[pz] = "saltada"; continue
        carpetas = []
        for i, h in enumerate(A[pz]):
            print(f"  tanda {i + 1} (altura {h}): el robot se mueve...", flush=True)
            rc, o = py(["camera_calib/calib_centrado.py", pz, "--radial", "--go", "--hover", str(h), "--offs", OFFS, *([] if i == 0 else ["--solo_vistas"])], 900)
            if rc != 0:
                print("\n".join(o.strip().splitlines()[-5:])); raise SystemExit(f"\n{NOMBRE[pz]}: FALLO. El brazo puede estar SOSTENIENDO: no sigo. Avisa antes de volver a ejecutar.")
            carpetas.append(Path([l for l in o.splitlines() if l.startswith("datos en")][-1].split()[2]))
        try:
            CE.ajustar_radial([str(c) for c in carpetas]); ok = json.loads(CE.MODELO_R.read_text())[pz]["activo"]; resumen[pz] = "ACTIVADA" if ok else "error >= 1 mm: no activada"
        except SystemExit as e: print(f"  {e}"); resumen[pz] = "fotos no validas: no activada"
        ajustar_lado(pz, carpetas); print(f"  {NOMBRE[pz]} listo. Quitalo de d5.")
    print("\nRESUMEN:"); [print(f"  {NOMBRE[k]}: {v}") for k, v in resumen.items()]


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "--preparar"]; malas = [x for x in args if x not in NOMBRE]
    if malas: raise SystemExit(f"pieza desconocida: {malas}. Opciones: {', '.join(NOMBRE)}")
    (preparar if "--preparar" in sys.argv else calibrar)(args or PIEZAS)
