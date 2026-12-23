#!/usr/bin/env python3
"""Lee el tablero en vivo con la vision robusta y deduce la jugada. NO toca el robot ni las camaras (pide las fotos al servidor).
  python -I jugada.py inicio      comprueba la posicion inicial y la guarda
  python -I jugada.py             que jugada se hizo desde la ultima posicion guardada
  ... jugada.py deshacer                                 vuelve a la posicion anterior"""
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
pass  # scservo_sdk / paquetes: se instalan con pip (ver requirements.txt)
sys.dont_write_bytecode = True
import en_vivo as V                                   # noqa: E402  (carga torch antes de anadir nada mas)
import chess                                          # noqa: E402
from casillas import NOMBRES, etiquetas_de_fen        # noqa: E402

ESTADO = AQUI / "estado_vision.json"
SIMBOLO = ["vacia", "blanca", "negra"]


def mirar(n=3):
    """Promedio de varias fotos; devuelve probabilidades (64, 3)."""
    suma = 0
    with tempfile.TemporaryDirectory() as d:
        for i in range(n):
            f = Path(d) / f"{i}.jpg"
            f.write_bytes(urllib.request.urlopen("http://127.0.0.1:8766/fixed_raw.jpg", timeout=5).read())
            suma = suma + V.leer(f)
            if i == 0:
                (AQUI / "ultima_vista.jpg").write_bytes(f.read_bytes())
            time.sleep(0.15)
    return suma / n


def puntaje(p, fen):
    return float(np.log(p[np.arange(64), etiquetas_de_fen(fen)] + 1e-6).sum())


def diferencias(p, fen):
    y, c = etiquetas_de_fen(fen), p.argmax(1)
    return [f"{NOMBRES[i]}: espero {SIMBOLO[y[i]]}, veo {SIMBOLO[c[i]]} ({p[i, c[i]]:.2f})" for i in range(64) if y[i] != c[i]]


def main():
    orden = sys.argv[1] if len(sys.argv) > 1 else "jugada"
    historia = json.loads(ESTADO.read_text()) if ESTADO.exists() else []
    if orden == "deshacer":
        historia = historia[:-1]
        ESTADO.write_text(json.dumps(historia))
        print("posicion guardada:", historia[-1] if historia else "ninguna")
        return
    t = time.time()
    p = mirar()
    if orden == "inicio":
        d = diferencias(p, chess.STARTING_FEN)
        print(f"posicion inicial: {64 - len(d)}/64 casillas | confianza minima {p.max(1).min():.2f} | {time.time() - t:.1f} s")
        for x in d:
            print("   ", x)
        if not d:
            ESTADO.write_text(json.dumps([chess.STARTING_FEN]))
        return
    if not historia:
        sys.exit("Primero: jugada.py inicio")
    tablero = chess.Board(historia[-1])
    opciones = []
    for m in tablero.legal_moves:
        b = tablero.copy(); b.push(m)
        opciones.append((puntaje(p, b.fen()), tablero.san(m), m.uci(), b.fen()))
    opciones.sort(reverse=True)
    quieto = puntaje(p, tablero.fen())
    mejor, san, uci, fen = opciones[0]
    quien = "blancas" if tablero.turn else "negras"
    if quieto >= mejor:
        print(f"no veo ninguna jugada nueva ({quien} por mover)")
        return
    margen = mejor - max(opciones[1][0], quieto) if len(opciones) > 1 else mejor - quieto
    d = diferencias(p, fen)
    if d or margen < 3:
        print(f"DUDOSO: lo mas parecido es {san} ({uci[:2]} -> {uci[2:4]}), margen {margen:.1f}")
        for x in d[:8]:
            print("   ", x)
        return
    ESTADO.write_text(json.dumps(historia + [fen]))
    print(f"jugada de las {quien}: {san} ({uci[:2]} -> {uci[2:4]}) | 64/64 casillas coinciden | margen {margen:.0f} | {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
