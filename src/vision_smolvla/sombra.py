#!/usr/bin/env python3
"""Compara el piloto de SmolVLA con el centrado actual en fotos de muñeca guardadas."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validar_centrado import ENTORNO, cargar_smol, caracteristicas, correccion_actual


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fotos", type=Path, nargs="+", help="fotos RGB de muñeca a 1280 × 720")
    ap.add_argument("--altura-mm", type=float, required=True, help="altura del TCP registrada al tomar las fotos")
    ap.add_argument("--regresor", type=Path, default=ENTORNO / "centrado_piloto.npz")
    ap.add_argument("--checkpoint", type=Path, default=ENTORNO / "model")
    ap.add_argument("--backbone", type=Path, default=ENTORNO / "backbone")
    a = ap.parse_args()
    if not np.isfinite(a.altura_mm):
        ap.error("--altura-mm debe ser finita")
    with np.load(a.regresor, allow_pickle=False) as piloto:
        pesos, sesgo = piloto["pesos"], piloto["sesgo"]
        min_h, max_h = piloto["alturas_mm"]
    torch.set_num_threads(4)
    modelo, _, _ = cargar_smol(a.checkpoint, a.backbone)
    for foto in a.fotos:
        imagen = cv2.imread(str(foto))
        if imagen is None:
            raise ValueError(f"no se pudo leer {foto}")
        clasico = correccion_actual(imagen, a.altura_mm)
        inicio = perf_counter()
        propuesta = caracteristicas(modelo, imagen, a.altura_mm) @ pesos + sesgo
        duracion_ms = (perf_counter() - inicio) * 1000
        print(json.dumps({
            "foto": str(foto),
            "modo": "observación",
            "ejes": ["lateral", "radial"],
            "altura_mm": a.altura_mm,
            "altura_en_rango": bool(min_h <= a.altura_mm <= max_h),
            "centrado_actual_mm": None if clasico is None else np.round(clasico, 2).tolist(),
            "smolvla_piloto_mm": [round(float(v), 2) for v in propuesta],
            "piloto_ms": round(duracion_ms, 1),
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
