#!/usr/bin/env python3
"""Examen en LAZO CERRADO: el gemelo y el Slotine-Li repiten jugadas reales SIN ver lo que hizo el robot (ninguna de
ellas entro en el ajuste), y se compara donde vibra uno y otro.
  env -u PYTHONPATH OMP_NUM_THREADS=1 /usr/bin/python3 validar_lazo.py"""
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import comun_gemelo as C            # noqa: E402
from control_run import a_rad       # noqa: E402


def anterior():
    """parametros del modelo que ya existia, en el mismo formato, para comparar"""
    from ajustar import previo
    P = previo()
    P[:, C.NOMBRES.index("J")] = np.maximum(P[:, C.NOMBRES.index("J")], 0.0)
    f = AQUI / "parametros_anterior.json"
    f.write_text(json.dumps(dict(nombres=C.NOMBRES, P=P.tolist())))
    return f


def correr(ref, destino, archivo):
    """ensayo.py contra el gemelo con los parametros de 'archivo'"""
    import os
    codigo = (f"import sys, runpy; sys.path.insert(0, {str(AQUI)!r}); import brazo_gemelo as B; "
              f"B.parametros.__defaults__ = (B.Path({str(archivo)!r}),); sys.argv = ['ensayo.py', {str(ref)!r}, {str(destino)!r}, '--gemelo']; "
              f"runpy.run_path({str(AQUI.parent / 'ensayo.py')!r}, run_name='__main__')")
    p = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, env=os.environ)
    f = sorted(glob.glob(str(destino / "curso_fino_*.npz")))
    if not f:
        if "guarda:" in p.stdout + p.stderr:                    # el gemelo se desboco y saltaron las guardas
            return None, [l for l in p.stdout.splitlines() if "DETENIDO" in l][-1]
        raise SystemExit((p.stdout + p.stderr)[-1500:])
    estado = [l for l in p.stdout.splitlines() if l.startswith("ronda")]
    return np.load(f[-1]), estado[-1] if estado else "?"


def vib(log, q_ref):
    k = log["k"]
    q = np.array([a_rad(a) for a in log["lectura"][:, :, 0]])
    e = q - q_ref[k]
    D = dict(q=q_ref[k])
    mm = C.punta_mm(D, C.rapida(e))
    desvio = C.punta_mm(D, e)
    return mm, desvio, e


def main():
    modelos = dict(anterior=anterior(), nuevo=AQUI / "parametros.json")
    salida = AQUI / "lazo"
    todo = {m: ([], []) for m in modelos}
    for ref in sorted((AQUI / "refs").glob("*.npz")):
        nombre = ref.stem
        real = np.load(glob.glob(str(Path(__file__).resolve().parents[2] / f"calibrado/partidas/20261208_{nombre}/curso_fino_*.npz"))[0])
        q_ref = np.load(ref)["q"]
        mm_r, desvio_r, e_r = vib(real, q_ref)
        linea = f"{nombre} real: {len(real['k']) / 100:5.1f} s, temblor {np.sqrt((mm_r ** 2).mean()):.2f} mm, se aparta del plan p95 {np.percentile(desvio_r, 95):4.1f} mm"
        print(linea)
        for m, archivo in modelos.items():
            destino = salida / f"{nombre}_{m}"
            for viejo in destino.glob("curso_*"):
                viejo.unlink()
            log, estado = correr(ref, destino, archivo)
            if log is None:
                print(f"   gemelo {m:8s}: SE DESBOCA ({estado.split('RuntimeError(')[-1].split(')')[0]})")
                continue
            mm_s, desvio_s, e_s = vib(log, q_ref)
            n = min(len(mm_r), len(mm_s))
            for i in range(0, n - 49, 50):
                todo[m][0].append(np.sqrt((mm_r[i:i + 50] ** 2).mean())); todo[m][1].append(np.sqrt((mm_s[i:i + 50] ** 2).mean()))
            q_r = np.array([a_rad(a) for a in real["lectura"][:n, :, 0]]); q_s = np.array([a_rad(a) for a in log["lectura"][:n, :, 0]])
            dif = C.punta_mm(dict(q=q_r), q_s - q_r)
            cortado = "CORTADA" in estado
            print(f"   gemelo {m:8s}: {len(log['k']) / 100:5.1f} s{' CORTADA' if cortado else '        '} temblor {np.sqrt((mm_s ** 2).mean()):.2f} mm | "
                  f"distancia al robot real: media {dif.mean():.2f} mm, p95 {np.percentile(dif, 95):.2f}")
    for m, (r, s) in todo.items():
        r, s = np.array(r), np.array(s)
        fuerte = r >= np.percentile(r, 90)
        print(f"TOTAL {m:8s}: {len(r)} medios segundos | temblor sim {s.mean():.2f} vs real {r.mean():.2f} mm | correlacion {np.corrcoef(r, s)[0, 1]:.2f} | "
              f"de los 10 % peores del robot, el gemelo tambien marca como altos {100 * (s[fuerte] >= np.percentile(s, 75)).mean():.0f} % (al azar seria 25 %)")


if __name__ == "__main__":
    main()
