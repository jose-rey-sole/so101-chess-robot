#!/usr/bin/env python3
"""CALIBRACION DEL ERROR DELANTE-ATRAS por casillas, con UN peon negro que recorre un circuito cerrado (2 vueltas) y la camara fija midiendo donde queda.
  ./py.sh control/calib_radial.py simular                 # comprueba que el brazo llega a todo el circuito (no mueve)
  ./py.sh control/calib_radial.py medir [--vueltas 2]     # MUEVE EL ROBOT. Peon negro en d7, resto vacio. Ctrl+C para parar; al repetir continua donde quedo
  ./py.sh control/calib_radial.py ajustar                 # repetibilidad, ajuste con la vuelta 1 y validacion en la vuelta 2; deja la correccion SIN activar
  ./py.sh control/calib_radial.py activar | desactivar
Modelo: error_final(destino) = posicion_inicial + f(destino) - f(origen). f(casilla) = a*x + b*y + c*x*y + d*y^2 (x = columna, y = fila, centradas). La parte constante no es observable asi."""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
DIR = ROOT / "reports/calib_radial"; CSV = DIR / "medidas.csv"; CORR = DIR / "correccion.json"
CIRCUITO = ["d7", "b5", "d4", "f5", "f7", "e7", "b7", "d5", "d2", "f3", "e6", "c6", "d7"]
CAMPOS = ["vuelta", "paso", "origen", "destino", "ini_lado", "ini_fondo", "ini_calidad", "fin_lado", "fin_fondo", "fin_calidad", "centrado_mm", "hora"]


def run(args, timeout=500):
    p = subprocess.run([str(ROOT / "py.sh"), *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout); return p.returncode, p.stdout + p.stderr


def base_args(a, b): return ["control/campana.py", a, b, "--pieza", "pawn", "--rapido", "--negras", "--vecinos", "--color_pieza", "N", "--mejorado", "--via_play"]


def simular():
    mal = []
    for a, b in zip(CIRCUITO, CIRCUITO[1:]):
        rc, out = run([*base_args(a, b), "--solo_simular"]); ok = rc == 0 and "simulacion OK" in out
        print(f"  {a}->{b}: {'OK' if ok else 'NO: ' + out.strip().splitlines()[-1][:160]}", flush=True)
        if not ok: mal.append((a, b))
    print("circuito completo alcanzable" if not mal else f"sin recorrido: {mal}")


def leer():
    if not CSV.exists(): return []
    return list(csv.DictReader(open(CSV)))


def exposicion(J, objetivo=120):
    """ajusta la exposicion de la camara fija hasta un brillo medio ~objetivo (con la imagen muy clara las casillas amarillas salen blancas)"""
    import cameras
    ex = 600
    for _ in range(6):
        subprocess.run(["v4l2-ctl", "-d", cameras.FIXED_DEV, "-c", f"exposure_time_absolute={ex - 1}"]); subprocess.run(["v4l2-ctl", "-d", cameras.FIXED_DEV, "-c", f"exposure_time_absolute={ex}"])
        time.sleep(2.5); m = float(J.frame(4).mean()); print(f"   exposicion {ex}: brillo {m:.0f}", flush=True)
        if abs(m - objetivo) <= 8: (ROOT / "reports/exposicion_fija.txt").write_text(str(ex)); return
        ex = int(np.clip(ex * (objetivo / m) ** 1.8, 100, 1200))
    print("   aviso: no llegue al brillo objetivo; revisa la luz")


def medir(vueltas):
    import jugar as J, revision as R
    DIR.mkdir(parents=True, exist_ok=True); srv = J.servidor()
    try:
        hechas = leer(); total = vueltas * (len(CIRCUITO) - 1); k0 = len(hechas)
        if k0 >= total: print("ya estan todas las medidas; ejecuta: ajustar"); return
        pares = list(zip(CIRCUITO, CIRCUITO[1:]))
        if k0 == 0:
            input("PREPARACION: deja el tablero COMPLETAMENTE VACIO, retira las manos y pulsa Enter... ")
            exposicion(J); J.calibrar_vacio(DIR, True)
            input(f"Ahora pon UN peon negro centrado en {pares[0][0]}, retira la mano y pulsa Enter. A partir de aqui EL ROBOT SE MUEVE (mano en la alimentacion)... ")
        if k0: input("CONTINUAR: el robot se va a mover (mano en la alimentacion). Pulsa Enter... ")
        rc, out = run(["control/go_park.py", "--go", "--release", "--si_ya_park"], 120)
        if rc: raise SystemExit("no pude aparcar: " + out[-300:])
        for k in range(k0, total):
            a, b = pares[k % len(pares)]; time.sleep(1.0); antes = J.frame(8); occ = J.ocupa(antes); llenas = sorted(q for q, v in occ.items() if v)
            if llenas != [a]: raise SystemExit(f"el tablero debe tener SOLO el peon en {a}; la camara ve piezas en {llenas or 'ninguna casilla'}. Corrigelo y repite 'medir'.")
            ini = R.base_pieza(antes, a)
            print(f"\n[{k + 1}/{total}] vuelta {k // len(pares) + 1}: {a} -> {b}   (estaba lado {ini['lado_mm']:+.1f}, fondo {ini['fondo_mm']:+.1f} mm)", flush=True)
            desde = R.tam_log(); rc, out = run(base_args(a, b))
            if rc or f"[{a}->{b}] hecho" not in out: raise SystemExit(f"el robot no completo {a}->{b}: {out.strip().splitlines()[-1][:250]}\nEl brazo puede estar SOSTENIENDO. No repitas sin revisarlo.")
            log = R.leer_log(desde); rc, out = run(["control/go_park.py", "--go", "--release", "--si_ya_park"], 120)
            if rc: raise SystemExit("no pude aparcar: " + out[-300:])
            time.sleep(1.2); desp = J.frame(8); fin = R.base_pieza(desp, b)
            fila = dict(vuelta=k // len(pares) + 1, paso=k % len(pares), origen=a, destino=b, ini_lado=ini["lado_mm"], ini_fondo=ini["fondo_mm"], ini_calidad=ini["calidad"],
                        fin_lado=fin["lado_mm"], fin_fondo=fin["fondo_mm"], fin_calidad=fin["calidad"], centrado_mm=log.get("centrado_mm"), hora=time.strftime("%T"))
            nuevo = not CSV.exists()
            with open(CSV, "a", newline="") as f:
                w = csv.DictWriter(f, CAMPOS); nuevo and w.writeheader(); w.writerow(fila)
            print(f"     quedo lado {fin['lado_mm']:+.1f}, fondo {fin['fondo_mm']:+.1f} mm (calidad {fin['calidad']})", flush=True)
            if k + 1 < total and (abs(fin["fondo_mm"]) > 4 or abs(fin["lado_mm"]) > 4):      # el error se ACUMULA de una jugada a otra y la garra deja de agarrar (27-nov, jugada 17: 6.4 mm)
                raise SystemExit(f"PAUSA: la pieza quedo a mas de 4 mm (lado {fin['lado_mm']:+.1f}, fondo {fin['fondo_mm']:+.1f}). El brazo esta aparcado: centra el peon en {b} a mano y vuelve a ejecutar 'medir'.")
        print("\nMEDIDAS COMPLETAS. Ejecuta: ./py.sh control/calib_radial.py ajustar")
    finally:
        if srv: srv.terminate()


def feats(sq):
    x, y = "abcdefgh".index(sq[0]) - 3.5, int(sq[1]) - 4.5; return np.array([x, y, x * y, y * y])


def f_de(w, sq): return float(feats(sq)[:len(w)] @ w)


def ajustar():
    D = [d for d in leer() if float(d["ini_calidad"]) >= 0.75 and float(d["fin_calidad"]) >= 0.75]
    if len(D) < 12: raise SystemExit(f"solo hay {len(D)} medidas buenas: hacen falta al menos 12")
    y = np.array([float(d["fin_fondo"]) - float(d["ini_fondo"]) for d in D]); v = np.array([int(d["vuelta"]) for d in D])
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
    print(f"{len(D)} medidas | error delante-atras del robot (fin - inicio): rms {rms(y):.2f} mm")
    por = {}
    for d, e in zip(D, y): por.setdefault((d["origen"], d["destino"]), []).append(e)
    dif = [x[0] - x[1] for x in por.values() if len(x) >= 2]
    if dif: print(f"repetibilidad (misma jugada, dos vueltas): rms de la diferencia {rms(dif) / np.sqrt(2):.2f} mm  <- error que NINGUNA calibracion puede quitar")
    tr, te = (v == 1, v >= 2) if (v >= 2).sum() >= 8 else (np.arange(len(D)) % 2 == 0, np.arange(len(D)) % 2 == 1)
    mejor = None
    for nombre, n in (("lineal", 2), ("curva", 4)):
        A = np.array([feats(d["destino"])[:n] - feats(d["origen"])[:n] for d in D])
        fit = lambda m: np.linalg.solve(A[m].T @ A[m] + 0.3 * np.eye(n), A[m].T @ y[m])
        w = fit(tr); antes, despues = rms(y[te]), rms(y[te] - A[te] @ w)
        print(f"  {nombre}: validacion en medidas no usadas para ajustar: {antes:.2f} -> {despues:.2f} mm")
        if mejor is None or despues < mejor[0]: mejor = (despues, antes, nombre, fit(np.ones(len(D), bool)))
    despues, antes, nombre, w = mejor; vale = despues < 0.8 * antes
    c = {s: -f_de(w, s) for s in (f + str(r) for f in "abcdefgh" for r in range(1, 9))}; media = np.mean(list(c.values()))
    c = {k: round(float(np.clip(x - media, -3.0, 3.0)), 2) for k, x in c.items()}                  # correccion en Y del mundo (+ = hacia las blancas), media cero, limitada a 3 mm
    CORR.write_text(json.dumps(dict(activo=False, util=bool(vale), modelo=nombre, rms_antes=round(antes, 2), rms_despues=round(despues, 2), y_mm=c, fecha=time.strftime("%F %T")), indent=1))
    print(f"mejor: {nombre}, {antes:.2f} -> {despues:.2f} mm. " + ("MEJORA suficiente (>20 %): puedes activarla con 'activar'." if vale else "NO mejora lo suficiente (<20 %): no la actives."))
    print("correccion por fila (mm, columna d):", {r: c[f"d{r}"] for r in range(1, 9)})


def activar(si):
    if not CORR.exists(): raise SystemExit("no hay correccion: ejecuta 'ajustar'")
    J_ = json.loads(CORR.read_text())
    if si and not J_.get("util"): raise SystemExit("la validacion dijo que no mejora lo suficiente: no la activo")
    J_["activo"] = si; CORR.write_text(json.dumps(J_, indent=1)); print("correccion", "ACTIVADA" if si else "desactivada")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("accion", choices=["simular", "medir", "ajustar", "activar", "desactivar"]); ap.add_argument("--vueltas", type=int, default=2); a = ap.parse_args()
    if a.accion == "simular": simular()
    elif a.accion == "medir": medir(a.vueltas)
    elif a.accion == "ajustar": ajustar()
    else: activar(a.accion == "activar")
