#!/usr/bin/env python3
"""Compara YOLO con las decisiones guardadas por jugar.py --yolo_sombra."""
import os
import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys


def detectar():
    """Entrada interna que corre en el entorno de Ultralytics."""
    from ultralytics import YOLO

    pedido = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        modelo = YOLO(pedido["pesos"])
        resultados = []
        for foto in pedido["fotos"]:
            prediccion = modelo.predict(foto, imgsz=1280, conf=0.25, device=0, verbose=False)[0]
            cajas = [
                (prediccion.names[int(clase)], float(confianza), [float(x0), float(y0), float(x1), float(y1)])
                for x0, y0, x1, y1, confianza, clase in prediccion.boxes.data.cpu().tolist()
            ]
            resultados.append(dict(cajas=cajas, ms=prediccion.speed))
    print(json.dumps(resultados, allow_nan=False))


def asignar(cajas, reticula):
    """Proyecta un punto cerca de la base de cada caja a la retícula a8–h1."""
    import cv2
    import numpy as np

    x, y = np.meshgrid(np.arange(7), np.arange(7))
    esquinas = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    homografia, _ = cv2.findHomography(reticula.reshape(49, 2), esquinas)
    if homografia is None:
        raise ValueError("la retícula de la partida no permite calcular la homografía")
    vistas = {}
    for clase, confianza, (x0, y0, x1, y1) in cajas:
        base = np.float32([[[(x0 + x1) / 2, y1 - 0.15 * (y1 - y0)]]])
        gx, gy = cv2.perspectiveTransform(base, homografia)[0, 0]
        if -1 <= gx < 7 and -1 <= gy < 7:
            casilla = f"{'abcdefgh'[int(gx + 1)]}{8 - int(gy + 1)}"
            if casilla not in vistas or confianza > vistas[casilla][1]:
                vistas[casilla] = (clase, confianza)
    return vistas


def proponer(tablero, vistas, virtuales=()):
    """Ordena jugadas legales usando solo evidencia positiva de las piezas vistas."""
    import chess

    def simbolos(posicion):
        return {chess.square_name(sq): ("w" if p.color else "b") + p.symbol().upper()
                for sq, p in posicion.piece_map().items()}

    def puntaje(piezas):
        total = 0.0
        for casilla, (clase, confianza) in vistas.items():
            if casilla in virtuales:
                continue
            esperada = piezas.get(casilla, "")
            peso = 1 if esperada == clase else 0.25 if esperada[:1] == clase[:1] else -1
            total += confianza * peso
        return total

    antes = simbolos(tablero)
    candidatos = [(puntaje(antes), None, False)]
    for jugada in tablero.legal_moves:
        despues = tablero.copy(stack=False)
        despues.push(jugada)
        piezas = simbolos(despues)
        evidencia = any(casilla not in virtuales and piezas.get(casilla) == clase
                        and antes.get(casilla) != clase and confianza >= 0.5
                        for casilla, (clase, confianza) in vistas.items())
        candidatos.append((puntaje(piezas), jugada, evidencia))
    if len(candidatos) < 2:
        return None, 0.0
    candidatos.sort(key=lambda c: c[0], reverse=True)
    mejor, jugada, evidencia = candidatos[0]
    margen = mejor - candidatos[1][0]
    return jugada.uci() if jugada and evidencia and margen >= 0.35 else None, margen


def estado_comparacion(actual, yolo):
    if yolo is None:
        return "sin_propuesta"
    if actual is None:
        return "sin_confirmacion_clasica"
    return "coinciden" if actual == yolo else "discrepan"


def muestras_guiadas(carpeta):
    import chess

    previo = None
    for linea in (carpeta / "registro.jsonl").read_text().splitlines():
        fila = json.loads(linea)
        if fila["san"].startswith("cobertura:"):
            raise ValueError("usa una partida guiada o manual con jugadas legales")
        fen = fila["fen"]
        anterior = chess.Board(previo or fen)
        jugada = None
        if previo is not None and previo != fen:
            jugada = anterior.parse_san(fila["san"])
            comparacion = anterior.copy(stack=False)
            comparacion.push(jugada)
            if comparacion.fen() != fen:
                raise ValueError(f"la jugada registrada no reproduce el FEN de {fila['foto']}")
        if fila["estable"]:
            yield dict(foto=fila["foto"], fen=anterior.fen(), virtuales=[], actual=None,
                       verdad=jugada.uci() if jugada else None, luz=fila["luz"])
        previo = fen


def estado_verdad(esperada, propuesta):
    if esperada == propuesta:
        return "correcta" if esperada else "sin_cambio_correcto"
    return "omitida" if propuesta is None else "propuesta_incorrecta"


def main():
    import chess
    import numpy as np

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("carpeta", type=Path, help="carpeta yolo_sombra o sesión capturada con --guiada")
    ap.add_argument("--pesos", required=True, type=Path)
    ap.add_argument("--guiada", action="store_true", help="compara contra las jugadas registradas durante la captura")
    ap.add_argument("--reticula", type=Path, help="retícula de la sesión guiada si se guardó fuera de su carpeta")
    a = ap.parse_args()
    carpeta = a.carpeta.resolve()
    try:
        if a.guiada:
            muestras = list(muestras_guiadas(carpeta))
            reticula = np.rot90(np.load(a.reticula or carpeta / "lattice_sesion.npy"), -1)
        else:
            muestras = [json.loads(linea) for linea in (carpeta / "muestras.jsonl").read_text().splitlines()]
            reticula = np.load(carpeta / "lattice_fija_px.npy")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    if not muestras:
        ap.error("no hay fotogramas registrados")
    pedido = dict(pesos=str(a.pesos.resolve()), fotos=[str(carpeta / m["foto"]) for m in muestras])
    python = Path(os.environ.get("SO101_TORCH_PYTHON", sys.executable))
    proceso = subprocess.run([str(python), "-I", str(Path(__file__).resolve()), "--detectar"],
                             input=json.dumps(pedido), text=True, stdout=subprocess.PIPE, check=True)
    resultados = json.loads(proceso.stdout)
    salida = carpeta / f"auditoria_{a.pesos.parent.parent.name}.jsonl"
    totales = Counter()
    with salida.open("w") as f:
        for muestra, resultado in zip(muestras, resultados, strict=True):
            vistas = asignar(resultado["cajas"], reticula)
            propuesta, margen = proponer(chess.Board(muestra["fen"]), vistas, muestra["virtuales"])
            if a.guiada:
                estado = estado_verdad(muestra["verdad"], propuesta)
                referencia = f"verdad={muestra['verdad'] or 'sin cambio'}"
            else:
                estado = estado_comparacion(muestra["actual"], propuesta)
                referencia = f"actual={muestra['actual'] or 'pendiente'}"
            totales[estado] += 1
            f.write(json.dumps({**muestra, "yolo": propuesta, "margen": round(margen, 3),
                                "comparacion": estado, "detecciones": vistas, "ms": resultado["ms"]}) + "\n")
            print(f"{muestra['foto']}  {referencia}  "
                  f"YOLO={propuesta or 'sin propuesta'}  casillas vistas={len(vistas)}")
    print(f"Auditoría guardada en {salida}")
    print("Comparación:", ", ".join(f"{k} {v}" for k, v in sorted(totales.items())))


if __name__ == "__main__":
    if sys.argv[1:] == ["--detectar"]:
        detectar()
    else:
        main()
