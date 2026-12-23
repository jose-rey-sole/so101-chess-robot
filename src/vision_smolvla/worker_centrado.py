#!/usr/bin/env python3
"""Predice la corrección del peón negro desde JPEG de muñeca por stdin."""
from base64 import b64decode
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import decodificar
from validar_centrado import ENTORNO, cargar_smol, caracteristicas


def main():
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        modelo, _, _ = cargar_smol(ENTORNO / "model", ENTORNO / "backbone")
        with np.load(ENTORNO / "centrado_piloto.npz", allow_pickle=False) as piloto:
            pesos, sesgo = piloto["pesos"], piloto["sesgo"]
            minimo, maximo = piloto["alturas_mm"]
        caracteristicas(modelo, np.zeros((720, 1280, 3), np.uint8), float((minimo + maximo) / 2))
    print(json.dumps({"listo": True, "altura_mm": [float(minimo), float(maximo)]}), flush=True)
    for linea in sys.stdin:
        try:
            pedido = json.loads(linea)
            altura = float(pedido["altura_mm"])
            if not minimo <= altura <= maximo:
                raise ValueError(f"Altura de captura fuera del rango del piloto: {altura:.1f} mm")
            inicio = perf_counter()
            imagen = decodificar(b64decode(pedido["jpeg"], validate=True), cv2.IMREAD_COLOR)
            correccion = caracteristicas(modelo, imagen, altura) @ pesos + sesgo
            if not np.isfinite(correccion).all():
                raise ValueError("Corrección inválida")
            respuesta = {"correccion_mm": [float(x) for x in correccion],
                         "ms": (perf_counter() - inicio) * 1000}
        except (ValueError, KeyError) as exc:
            respuesta = {"error": str(exc)}
        print(json.dumps(respuesta, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
