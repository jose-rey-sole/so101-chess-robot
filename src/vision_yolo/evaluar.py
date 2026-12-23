#!/usr/bin/env python3
"""Compara ambos detectores por casilla, sobre las mismas fotos y luces."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROYECTO = ROOT.parent
CLASES = [f"{color}{pieza}" for color in "wb" for pieza in "PNBRQK"]
COLORES = {"w": "B", "b": "N"}


def fen_map(fen):
    """Lee la distribución sin depender de python-chess."""
    tablero = {}
    for fila, texto in enumerate(fen.split()[0].split("/")):
        columna = 0
        for simbolo in texto:
            if simbolo.isdigit():
                columna += int(simbolo)
            else:
                casilla = f"{'abcdefgh'[columna]}{8 - fila}"
                tablero[casilla] = ("w" if simbolo.isupper() else "b") + simbolo.upper()
                columna += 1
    return tablero


def asignar(resultado, quads, conf):
    """Asigna el centro de la caja a una casilla dentro del tablero."""
    casillas = list(quads)
    esquinas = np.asarray(list(quads.values()), dtype=np.float32)
    if esquinas.shape != (64, 4, 2) or not np.isfinite(esquinas).all():
        raise ValueError("se requieren los 64 cuadriláteros del tablero")
    centros = esquinas.mean(axis=1)
    contorno = cv2.convexHull(esquinas.reshape(-1, 2))
    detecciones = {}
    for caja in resultado.boxes.data.detach().cpu().numpy():
        x0, y0, x1, y1, confianza, clase = caja
        if confianza < conf:
            continue
        centro = (float((x0 + x1) / 2), float((y0 + y1) / 2))
        if cv2.pointPolygonTest(contorno, centro, False) < 0:
            continue
        casilla = casillas[int(np.argmin(np.sum((centros - centro) ** 2, axis=1)))]
        etiqueta = resultado.names[int(clase)]
        if etiqueta not in CLASES:
            raise ValueError(f"clase inesperada: {etiqueta}")
        if casilla not in detecciones or confianza > detecciones[casilla][1]:
            detecciones[casilla] = (etiqueta, float(confianza))
    return detecciones


def versiones_luz(img, quads):
    """Mantiene el lattice y altera solo la imagen que recibe cada detector."""
    yield "original", img
    luz = img.astype(np.float32) / 255.0
    yield "tenue", np.uint8(luz * (255 * 0.45))
    yield "brillo", np.uint8(np.clip(luz * 1.45 + 0.04, 0, 1) * 255)
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    reflejo = luz.copy()
    for casilla, sigma in (("c2", 100), ("f7", 115)):
        x, y = np.mean(quads[casilla], axis=0)
        mancha = 0.72 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
        reflejo += mancha[..., None]
    yield "reflejo", np.uint8(np.clip(reflejo, 0, 1) * 255)


def calibracion_sesion(sesion, sesiones):
    """Recupera el lattice, el fondo y el umbral del arranque histórico."""
    carpeta = PROYECTO / "reports/phase5_handeye"
    indice = sesiones.index(sesion)
    lattice = next((s / "lattice_anterior.npy" for s in sesiones[indice + 1:]
                    if (s / "lattice_anterior.npy").is_file()), carpeta / "lattice_fija_px.npy")
    fondo = sesion / "tablero_vacio.png"
    if not fondo.is_file():
        raise ValueError(f"falta el fondo original de {sesion.name}")
    log = (sesion / "registro.txt").read_text(errors="replace")
    umbrales = re.findall(r"< umbral (\d+) <", log)
    umbral = float(umbrales[-1]) if umbrales else 145.0
    return lattice, fondo, umbral


def contar(verdad, pred, exacta=False):
    medidas = Counter(casillas=64, piezas=len(verdad), fotos=1)
    for archivo in "abcdefgh":
        for fila in "12345678":
            sq = archivo + fila
            t = verdad.get(sq)
            etiqueta = pred.get(sq)
            t_color = COLORES[t[0]] if t else None
            color = COLORES[etiqueta[0]] if exacta and etiqueta else etiqueta
            medidas["falsos_positivos"] += t is None and color is not None
            medidas["piezas_no_vistas"] += t is not None and color is None
            medidas["color_errado"] += t_color is not None and color is not None and t_color != color
            medidas["error_color_ocupacion"] += t_color != color
            if exacta:
                medidas["error_tipo_color"] += t != etiqueta
                medidas["tipo_color_acertado_en_piezas"] += t is not None and t == etiqueta
    medidas["fotos_exactas_color_ocupacion"] = int(medidas["error_color_ocupacion"] == 0)
    return medidas


def evaluar(pesos, fotos, meta, conf, imgsz, device):
    sys.path.insert(0, str(PROYECTO / "camera_calib"))
    import ocupacion as actual

    modelo = None
    if pesos is not None:
        from ultralytics import YOLO
        modelo = YOLO(str(pesos))
        if set(modelo.names.values()) != set(CLASES):
            raise ValueError("los pesos deben tener las 12 clases de Cherry_Bot")
    sesiones = sorted(p for p in (PROYECTO / "reports/partidas").iterdir() if p.is_dir())
    totales, detalle, latencias = {}, [], []
    configuracion_actual = actual.LAT, actual.REF, actual.umbral_color
    try:
        for foto in fotos:
            datos = meta[foto.name]
            verdad = fen_map(datos["fen"])
            imagen = cv2.imread(str(foto))
            if imagen is None:
                raise ValueError(f"no se puede leer {foto}")
            sesion = PROYECTO / "reports/partidas" / "_".join(foto.name.split("_", 2)[:2])
            actual.LAT, actual.REF, umbral = calibracion_sesion(sesion, sesiones)
            actual.umbral_color = lambda umbral=umbral: umbral
            for variante, img in versiones_luz(imagen, datos["quads"]):
                antes, _ = actual.ocupacion_por_casilla(img)
                a = contar(verdad, antes)
                metrica = totales.setdefault(variante, {"actual": Counter(), "yolo": Counter()})
                metrica["actual"].update(a)
                fila = {"foto": foto.name, "variante": variante, "actual": dict(a)}
                if modelo is not None:
                    inicio = perf_counter()
                    resultados = modelo.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)
                    cajas = asignar(resultados[0], datos["quads"], conf)
                    latencias.append((perf_counter() - inicio) * 1000)
                    y = contar(verdad, {k: v[0] for k, v in cajas.items()}, exacta=True)
                    metrica["yolo"].update(y)
                    fila["yolo"] = dict(y)
                detalle.append(fila)
    finally:
        actual.LAT, actual.REF, actual.umbral_color = configuracion_actual
    latencia = {"p50": float(np.percentile(latencias[1:], 50)), "p95": float(np.percentile(latencias[1:], 95))} if len(latencias) > 1 else None
    return {"totales": totales, "detalle": detalle, "latencia_ms": latencia}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pesos", type=Path, nargs="?", help="best.pt. Sin pesos mide solo el detector actual.")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--dir", type=Path, default=ROOT / "dataset/images/val")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    meta = json.loads((ROOT / "dataset/meta.json").read_text())
    fotos = [p for p in sorted(a.dir.glob("*.jpg")) if meta.get(p.name, {}).get("split") == "val"]
    if not fotos:
        ap.error("no hay fotos de validación con metadatos")
    resultado = evaluar(a.pesos, fotos, meta, a.conf, a.imgsz, a.device)
    print(f"Validación: {len(fotos)} fotos de {len({tuple(p.name.split('_', 2)[:2]) for p in fotos})} sesiones")
    for variante, detectores in resultado["totales"].items():
        print(variante)
        for nombre, m in detectores.items():
            if m:
                print(f"  {nombre:6s} {m['error_color_ocupacion']}/{m['casillas']} errores vacía/blanca/negra"
                      f" | FP {m['falsos_positivos']} | FN {m['piezas_no_vistas']} | color errado {m['color_errado']}")
                if nombre == "yolo":
                    print(f"         tipo y color exactos: {m['tipo_color_acertado_en_piezas']}/{m['piezas']} piezas")
    if resultado["latencia_ms"]:
        print(f"YOLO, latencia entre imágenes: {resultado['latencia_ms']}")
    if a.json:
        a.json.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
