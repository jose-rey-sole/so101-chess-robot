#!/usr/bin/env python3
"""Compara una foto de muñeca y el promedio de dos en el mismo hover."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import decodificar
from validar_centrado import ENTORNO, cargar_smol, caracteristicas, correccion_actual

URL_MUNECA = "http://127.0.0.1:8766/wrist_raw.jpg"
PAUSA_FOTOGRAMA = 0.06


def foto_muneca():
    try:
        with urlopen(URL_MUNECA, timeout=2) as respuesta:
            return respuesta.read()
    except URLError as exc:
        raise RuntimeError(f"la cámara de muñeca no entrega imagen en {URL_MUNECA}") from exc


def comparar(a):
    if a.fotos:
        primera, segunda = (p.read_bytes() for p in a.fotos)
    else:
        foto_muneca()  # Comprueba que responde antes de cargar el modelo.
    with np.load(a.regresor, allow_pickle=False) as piloto:
        pesos, sesgo = piloto["pesos"], piloto["sesgo"]
        altura_min, altura_max = piloto["alturas_mm"]
    torch.set_num_threads(4)
    modelo, _, _ = cargar_smol(ENTORNO / "model", ENTORNO / "backbone")
    imagen_prueba = decodificar(primera if a.fotos else foto_muneca(), cv2.IMREAD_COLOR)
    caracteristicas(modelo, imagen_prueba, a.altura_mm)  # Calienta la GPU antes de medir.

    inicio = perf_counter()
    if not a.fotos:
        primera = foto_muneca()
    una = decodificar(primera, cv2.IMREAD_COLOR)
    una_ms = (perf_counter() - inicio) * 1000

    if not a.fotos:
        sleep(PAUSA_FOTOGRAMA)
        segunda = foto_muneca()
        if primera == segunda:
            raise RuntimeError("la muñeca entregó dos veces el mismo fotograma")
        sleep(PAUSA_FOTOGRAMA)
    dos = decodificar(segunda, cv2.IMREAD_COLOR)
    promedio = np.mean([una.astype(np.float32), dos.astype(np.float32)], axis=0).astype(np.uint8)
    promedio_ms = (perf_counter() - inicio) * 1000

    mediciones = {}
    correcciones = {}
    for nombre, imagen, captura_ms in (("una_foto", una, una_ms), ("promedio_dos", promedio, promedio_ms)):
        inicio_clasico = perf_counter()
        clasico = correccion_actual(imagen, a.altura_mm)
        clasico_ms = (perf_counter() - inicio_clasico) * 1000
        inicio_inferencia = perf_counter()
        propuesta = caracteristicas(modelo, imagen, a.altura_mm) @ pesos + sesgo
        smolvla_ms = (perf_counter() - inicio_inferencia) * 1000
        correcciones[nombre] = (clasico, propuesta)
        mediciones[nombre] = {
            "captura_y_decodificacion_ms": round(captura_ms, 1),
            "centrado_actual_mm": None if clasico is None else np.round(clasico, 2).tolist(),
            "centrado_actual_ms": round(clasico_ms, 1),
            "smolvla_sombra_mm": [round(float(eje), 2) for eje in propuesta],
            "smolvla_ms": round(smolvla_ms, 1),
        }
    clasico_una, smolvla_una = correcciones["una_foto"]
    clasico_dos, smolvla_dos = correcciones["promedio_dos"]
    diferencia_clasica = None
    if clasico_una is not None and clasico_dos is not None:
        diferencia_clasica = round(float(np.linalg.norm(clasico_una - clasico_dos)), 2)
    resultado = {
        "entrada": "archivos" if a.fotos else "camara_muneca",
        "altura_tcp_mm": a.altura_mm,
        "altura_en_rango_piloto": bool(altura_min <= a.altura_mm <= altura_max),
        "ejes": ["lateral", "radial"],
        "diferencia_una_vs_dos_mm": {
            "centrado_actual": diferencia_clasica,
            "smolvla_sombra": round(float(np.linalg.norm(smolvla_una - smolvla_dos)), 2),
        },
        **mediciones,
    }
    if a.salida:
        a.salida.mkdir(parents=True)
        (a.salida / "una.jpg").write_bytes(primera)
        (a.salida / "segunda.jpg").write_bytes(segunda)
        cv2.imwrite(str(a.salida / "promedio.png"), promedio)
        (a.salida / "comparacion.json").write_text(json.dumps(resultado, indent=2) + "\n")
    return resultado


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--altura-mm", type=float, required=True, help="altura medida del TCP en el hover")
    ap.add_argument("--fotos", type=Path, nargs=2, help="dos capturas guardadas; por defecto lee la cámara")
    ap.add_argument("--regresor", type=Path, default=ENTORNO / "centrado_piloto.npz")
    ap.add_argument("--salida", type=Path, help="carpeta nueva para guardar el par y la comparación")
    a = ap.parse_args()
    if not np.isfinite(a.altura_mm):
        ap.error("--altura-mm debe ser finita")
    if a.salida and a.salida.exists():
        ap.error("--salida debe ser una carpeta nueva")
    try:
        print(json.dumps(comparar(a), indent=2))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
