#!/usr/bin/env python3
"""Prueba fuera de línea un regresor XY con el encoder visual congelado de SmolVLA."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import ENTORNO, PROYECTO, cargar_smol, resumen

sys.path.insert(0, str(PROYECTO / "camera_calib"))
import centrado


@dataclass
class Vista:
    sesion: str
    archivo: Path
    altura_mm: float
    desfase_mm: np.ndarray


def cargar_vistas(carpeta):
    """Reconstruye los desfases de encoder en los mismos ejes del centrado actual."""
    vistas = []
    for metadatos in sorted(carpeta.glob("*/datos.json")):
        datos = json.loads(metadatos.read_text())
        if (datos["pieza"], datos["color"]) != ("pawn", "N"):
            continue
        centro = np.asarray(datos["centro_d5_mm"], dtype=np.float64)
        punto_nominal = centro + datos["comp_destino_mm"]
        radial = centro / np.linalg.norm(centro)
        lateral = np.asarray(datos["tangente"], dtype=np.float64)
        for v in datos["vistas"]:
            if not v["foto"].startswith("vista_"):
                continue
            x, y, z = v["tcp_mm"]
            diferencia = np.array([x, y]) - punto_nominal
            lateral_mm = v["lateral_encoders_mm"]
            radial_mm = v.get("radial_encoders_mm", float(diferencia @ radial))
            archivo = metadatos.with_name(v["foto"] + ".jpg")
            if not archivo.is_file():
                raise FileNotFoundError(archivo)
            if abs(float(diferencia @ lateral) - lateral_mm) > 0.03:
                raise ValueError(f"convención lateral inconsistente en {archivo}")
            vistas.append(Vista(metadatos.parent.name, archivo, z, np.array([lateral_mm, radial_mm])))
    return vistas


def con_luz(img, ganancia=1.0, gamma=1.0, reflejo=0.0, centro=(540, 430), sigma=100):
    if ganancia == 1.0 and gamma == 1.0 and reflejo == 0.0:
        return img
    normalizada = np.clip(img.astype(np.float32) * (ganancia / 255.0), 0, 1) ** gamma
    if reflejo:
        yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
        x, y = centro
        normalizada += (reflejo * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)))[..., None]
    return np.uint8(np.clip(normalizada, 0, 1) * 255)


PRUEBAS = {
    "original": {},
    "tenue": {"ganancia": 0.47},
    "brillo": {"ganancia": 1.42, "gamma": 0.75},
    "reflejo": {"reflejo": 0.58, "centro": (545, 435), "sigma": 100},
}
AUMENTOS = [
    {},
    {"ganancia": 0.60},
    {"ganancia": 1.25, "gamma": 0.81},
    {"reflejo": 0.34, "centro": (510, 390), "sigma": 80},
    {"reflejo": 0.44, "centro": (620, 470), "sigma": 125},
]


def caracteristicas(modelo, imagen, altura_mm):
    # Misma zona visible del tablero que utiliza el detector de muñeca. Se
    # conserva la estructura espacial de los parches para localizar la pieza.
    if imagen.shape[:2] != (720, 1280):
        raise ValueError(f"resolución de muñeca inesperada: {imagen.shape}")
    rgb = cv2.cvtColor(imagen[290:690, 310:920], cv2.COLOR_BGR2RGB)
    lote = {
        "observation.images.camera2": torch.from_numpy(rgb).to("cuda").permute(2, 0, 1)[None],
    }
    with torch.inference_mode():
        fotogramas, _ = modelo.prepare_images(lote)
        emb = modelo.model.vlm_with_expert.embed_image(fotogramas[0]).float()[0]
        posiciones = emb - emb.mean(dim=0, keepdim=True)
        x = torch.nn.functional.normalize(posiciones.flatten(), dim=0).cpu().numpy()
    return np.r_[x, (altura_mm - 80.0) / 125.0]


def correccion_actual(img, altura_mm):
    medida = centrado.detectar(img, "N", pieza="pawn")
    if medida is None:
        return None
    # Con d=0, ambos modelos devuelven el desplazamiento desde los pads actuales.
    e_lateral = centrado.desfase_pieza(medida["u"], altura_mm, 0.0, "pawn")
    e_radial = centrado.desfase_radial(medida["v"], altura_mm, 0.0, "pawn")
    if e_lateral is None or e_radial is None:
        return None
    correccion = np.array([e_lateral, e_radial])
    return correccion if np.isfinite(correccion).all() else None


def entrenar_ridge(x, y, alpha=0.03):
    """Ajusta dos salidas en mm sobre rasgos congelados, sin conjuntos externos."""
    x = np.asarray(x, dtype=np.float64)
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc = x - mx
    pesos = xc.T @ np.linalg.solve(xc @ xc.T + alpha * np.eye(len(x)), y - my)
    return pesos, my - mx @ pesos


def metricas(predicciones, verdad):
    disponibles = [i for i, p in enumerate(predicciones) if p is not None]
    errores = np.linalg.norm(np.asarray([predicciones[i] for i in disponibles]) - verdad[disponibles], axis=1) if disponibles else np.array([])
    return {
        "propuestas": len(disponibles),
        "total": len(verdad),
        "dentro_2mm": int(np.sum(errores <= 2.0)),
        "mae_euclideo_mm": round(float(np.mean(errores)), 2) if errores.size else None,
        "p95_mm": round(float(np.percentile(errores, 95)), 2) if errores.size else None,
    }


def con_margen(correccion, vista, margen_mm):
    """El límite del ejecutor se mide desde el hover nominal, en vez de la pose medida."""
    if correccion is None or np.linalg.norm(correccion + vista.desfase_mm) > margen_mm:
        return None
    return correccion


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=ENTORNO / "model")
    ap.add_argument("--backbone", type=Path, default=ENTORNO / "backbone")
    ap.add_argument("--capturas", type=Path, default=PROYECTO / "reports/centrado")
    ap.add_argument("--json", type=Path, default=ENTORNO / "validacion_centrado.json")
    ap.add_argument("--margen-mm", type=float, default=8.0)
    ap.add_argument("--exportar", type=Path, help="guarda un regresor piloto ajustado con todas las sesiones")
    a = ap.parse_args()
    if not np.isfinite(a.margen_mm) or a.margen_mm <= 0:
        ap.error("--margen-mm debe ser positivo y finito")
    vistas = cargar_vistas(a.capturas)
    sesiones = sorted({v.sesion for v in vistas})
    if len(sesiones) < 3:
        raise SystemExit("Se necesitan al menos tres sesiones de peón negro")
    print(f"{len(vistas)} vistas de {len(sesiones)} sesiones", flush=True)
    torch.set_num_threads(4)
    modelo, _, _ = cargar_smol(a.checkpoint, a.backbone)
    verdad = -np.stack([v.desfase_mm for v in vistas])
    entrenamiento = []
    x_prueba = {k: [] for k in PRUEBAS}
    anterior = {k: [] for k in PRUEBAS}
    tiempos = []
    for i, v in enumerate(vistas):
        img = cv2.imread(str(v.archivo))
        if img is None:
            raise ValueError(f"no se pudo leer {v.archivo}")
        entrenamiento.append([caracteristicas(modelo, con_luz(img, **p), v.altura_mm) for p in AUMENTOS])
        for nombre, luz in PRUEBAS.items():
            alterada = con_luz(img, **luz)
            inicio = perf_counter()
            x_prueba[nombre].append(caracteristicas(modelo, alterada, v.altura_mm))
            if i:
                tiempos.append((perf_counter() - inicio) * 1000)
            anterior[nombre].append(correccion_actual(alterada, v.altura_mm))

    x_ent = np.asarray(entrenamiento)
    grupos = np.asarray([v.sesion for v in vistas])
    predicho = {k: np.zeros_like(verdad) for k in PRUEBAS}
    for sesion in sesiones:
        train = grupos != sesion
        prueba = ~train
        x = x_ent[train].reshape(-1, x_ent.shape[-1])
        y = np.repeat(verdad[train], len(AUMENTOS), axis=0)
        pesos, sesgo = entrenar_ridge(x, y)
        for nombre, rasgos in x_prueba.items():
            predicho[nombre][prueba] = np.asarray(rasgos)[prueba] @ pesos + sesgo

    resultados = {}
    for nombre in PRUEBAS:
        actual_valido = [con_margen(p, v, a.margen_mm) for p, v in zip(anterior[nombre], vistas)]
        smol_valido = [con_margen(p, v, a.margen_mm) if np.linalg.norm(p) <= a.margen_mm else None
                       for p, v in zip(predicho[nombre], vistas)]
        respaldo = [p if p is not None else q for p, q in zip(actual_valido, smol_valido)]
        resultados[nombre] = {
            "encoder_smolvla": metricas(predicho[nombre], verdad),
            "centrado_actual_sin_guardas": metricas(anterior[nombre], verdad),
            "centrado_actual": metricas(actual_valido, verdad),
            "actual_con_respaldo": metricas(respaldo, verdad),
            "consultas_smolvla": sum(p is None for p in actual_valido),
            "reposo": metricas(np.zeros_like(verdad), verdad),
        }
        print(nombre, json.dumps(resultados[nombre], ensure_ascii=False), flush=True)
    resultado = {
        "punto_calibracion": "d5",
        "pieza": "peón negro",
        "referencia": "corrección según encoders respecto a una pieza supuesta centrada",
        "corte": "una sesión completa fuera en cada ajuste del regresor",
        "margen_mm": a.margen_mm,
        "sesiones": {s: int(np.sum(grupos == s)) for s in sesiones},
        "encoder_visual_ms": resumen(tiempos),
        "resultados": resultados,
        "vistas": [{
            "archivo": str(v.archivo.resolve()), "altura_mm": v.altura_mm,
            "correccion_referencia_mm": verdad[i].tolist(),
            "encoder_smolvla_mm": {k: predicho[k][i].tolist() for k in PRUEBAS},
            "centrado_actual_mm": {k: None if anterior[k][i] is None else anterior[k][i].tolist() for k in PRUEBAS},
        } for i, v in enumerate(vistas)],
    }
    a.json.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n")
    print(f"Encoder visual: {resultado['encoder_visual_ms']} | {a.json}", flush=True)
    if a.exportar:
        x = x_ent.reshape(-1, x_ent.shape[-1])
        y = np.repeat(verdad, len(AUMENTOS), axis=0)
        pesos, sesgo = entrenar_ridge(x, y)
        alturas = [v.altura_mm for v in vistas]
        with a.exportar.open("wb") as destino:
            np.savez_compressed(destino, pesos=pesos.astype(np.float32), sesgo=sesgo.astype(np.float32),
                                alturas_mm=[min(alturas), max(alturas)], sesiones=sesiones)
        print(f"Regresor piloto para observación: {a.exportar}", flush=True)


if __name__ == "__main__":
    main()
