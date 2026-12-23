#!/usr/bin/env python3
"""Fotos para calibrar el CENTRADO LATERAL de la pinza con la camara de muneca.
La pinza centra la pieza al cerrar: tras soltarla en el destino, la vista desde justo encima es la referencia de desfase 0. Despues se mueve la pinza arriba a desfases laterales conocidos.
  ./py.sh camera_calib/calib_centrado.py PIEZA [--color N|B] [--go]      # pieza sola en d4; la deja en d5. Sin --go solo simula las vistas."""
import argparse, json, re, subprocess, sys, time
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from chess_board import Board
from mirror_raw_readonly import CAL, to_model
import campana as C
OFFS = (0.0, 6.0, -6.0, 3.0, -3.0)          # mm, perpendicular al radio (eje de cierre de la pinza)


def py(args, timeout=400):
    p = subprocess.run([str(ROOT / "py.sh"), *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout); return p.returncode, p.stdout + "\n" + p.stderr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pieza"); ap.add_argument("--color", default="N", choices=["N", "B"]); ap.add_argument("--go", action="store_true"); ap.add_argument("--apertura", default=None, help="margen de apertura (mm) SOLO para el movimiento inicial de calibracion (sin vecinas)"); ap.add_argument("--hover", type=float, default=None, help="extra_hover_mm de las vistas (para calibrar la escala a otras alturas)"); ap.add_argument("--solo_vistas", action="store_true", help="la pieza ya esta en d5 recien colocada"); ap.add_argument("--offs", default=None, help="desfases en mm separados por coma, p. ej. 0,5,-5"); ap.add_argument("--radial", action="store_true", help="vistas desplazadas DELANTE-ATRAS (a lo largo del radio) en vez de de lado"); a = ap.parse_args()
    cfg = load_config(); cal = json.loads(CAL.read_text()); kin = SO101Kin(cfg=cfg); board = Board(cfg, "black")
    out = ROOT / "reports/centrado" / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.pieza}_{a.color}{'' if a.hover is None else f'_h{a.hover:.0f}'}{'_radial' if a.radial else ''}"; out.mkdir(parents=True)
    if a.go and not a.solo_vistas:
        rc, o = py(["control/campana.py", "d4", "d5", "--pieza", a.pieza, "--rapido", "--negras", "--vecinos", "--color_pieza", a.color, "--mejorado", "--via_play", *(["--open_margin", a.apertura] if a.apertura else [])], 590); print(o.strip().splitlines()[-1])
        if rc != 0 or "[d4->d5] hecho" not in o: raise SystemExit("el movimiento inicial no termino: no sigo")
    log = (ROOT / "reports/campana_log.txt").read_text(errors="ignore")
    bloques = [b for b in log.split("\n$ pick_place_real ") if b.startswith("d4 d5 ") and f"--piece {a.pieza} " in b and "--optimizar" in b and "PLAN d4->d5" in b and ("SIMULACION OK" in b or "ETAPAS COMPLETADAS" in b)]
    if not bloques and not a.go:
        py(["control/campana.py", "d4", "d5", "--pieza", a.pieza, "--rapido", "--negras", "--vecinos", "--color_pieza", a.color, "--mejorado", "--solo_simular"]); print("(configuracion buscada: vuelve a lanzar la simulacion)"); return
    if not bloques: raise SystemExit("no hay un movimiento d4->d5 de esta pieza en el registro")
    b = bloques[-1]; cmd = b.split("\n")[0].split()[2:]; cmd = [x for x in cmd if x != "--go"]
    if "--pose" in cmd: i = cmd.index("--pose"); cmd = cmd[:cmd.index("--pose")]
    if a.hover is not None: cmd[cmd.index("--extra_hover_mm") + 1] = str(a.hover)
    if "--centrar" in cmd: i = cmd.index("--centrar"); del cmd[i:i + 2]                 # en las vistas de calibracion no se centra (ni se aborta si falta un fotograma)
    cd = np.array([float(v) for v in re.search(r"destino \[([-\d.]+), ([-\d.]+)\] mm", b).groups()])
    c = board.square_center("d5")[:2] * 1000; u = c / np.linalg.norm(c); t = np.array([-u[1], u[0]]); t = t if t[0] >= 0 else -t
    filas = []

    def foto(nombre, pedido):
        from random_squares import Driver; from mirror_raw_readonly import IDS
        d = Driver(cfg["real_robot"]["port"])
        try: raw = {n: d.r2(i, 56) for n, i in IDS.items()}
        finally: d.close()
        q = to_model({n: float(v) for n, v in raw.items()}, cfg, cal)[:5]; p, R = kin.fk(q)
        time.sleep(0.5)
        import ocupacion as O, urllib.request
        img = None
        for _ in range(4): img = cv2.imdecode(np.frombuffer(urllib.request.urlopen("http://127.0.0.1:8766/wrist_raw.jpg", timeout=5).read(), np.uint8), 1); time.sleep(0.15)
        otra = cv2.imdecode(np.frombuffer(urllib.request.urlopen("http://127.0.0.1:8766/wrist_raw.jpg", timeout=5).read(), np.uint8), 1)
        if otra is None or np.array_equal(otra, img): raise SystemExit("la camara de muneca no entrega fotogramas nuevos (revisa el cable USB): paro; el brazo queda sosteniendo")
        cv2.imwrite(str(out / f"{nombre}.jpg"), img)
        ideal = np.r_[c + cd, 0]; lat = float((p[:2] * 1000 - ideal[:2]) @ t); rad = float((p[:2] * 1000 - ideal[:2]) @ u)
        filas.append(dict(foto=nombre, pedido_mm=pedido, lateral_encoders_mm=lat, radial_encoders_mm=rad, tcp_mm=(p * 1000).round(2).tolist(), R=np.round(R, 5).tolist(), q=np.round(q, 5).tolist()))
        (out / "datos.json").write_text(json.dumps(dict(pieza=a.pieza, color=a.color, comp_destino_mm=cd.tolist(), centro_d5_mm=c.tolist(), tangente=t.tolist(), vistas=filas), indent=1))
        print(f"   foto {nombre}: TCP {np.round(p*1000,1)} mm | desfase lateral {lat:+.1f} mm, delante-atras {rad:+.1f} mm (pedido {pedido:+.0f})")

    # (sin foto "recien soltada": con --via_play el brazo ya esta en park al terminar el movimiento; la vista 0 es la referencia)
    def ruta(destino):
        rc, o = py(["control/ruta.py", destino, "--go"]); print(o.strip().splitlines()[-1][:160])
        if rc: raise SystemExit(f"no pude ir a {destino} (el brazo queda sosteniendo)")

    for k, off in enumerate(OFFS if a.offs is None else [float(x) for x in a.offs.split(",")]):
        if a.go: ruta("play")                                                   # cada vista parte de play
        src = cd + off * (u if a.radial else t)
        args = ["control/pick_place_real.py", "d5", "d4", *cmd, "--comp_src", f"{src[0]:.2f}", f"{src[1]:.2f}", "--from_label", "a hover origen", "--until", "a hover origen"]
        if a.go: args.append("--go")
        rc, o = py(args)
        ok = rc == 0 and ("ETAPAS COMPLETADAS" in o if a.go else "SIMULACION OK" in o)
        print(f"vista {k} (desfase {off:+.0f} mm): {'ok' if ok else 'FALLO'}")
        if not ok:
            (out / f"fallo_{k}.txt").write_text(o); print("\n".join(o.strip().splitlines()[-6:])); raise SystemExit("paro aqui" + (" (el brazo queda sosteniendo)" if a.go else ""))
        if a.go: foto(f"vista_{k}_{off:+.0f}", off)
    if a.go:
        ruta("play"); ruta("park")
    print("datos en", out)


if __name__ == "__main__": main()
