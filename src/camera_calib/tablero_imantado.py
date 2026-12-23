"""Actualiza la cámara fija con el tablero imantado vacío."""
import json
import time

import cv2
import numpy as np

from servo_hibrido import foto, pose_fija
from verificar_fija import centers


def ejes(reticula):
    horizontal = (reticula[:, -1] - reticula[:, 0]).mean(axis=0)
    vertical = (reticula[-1] - reticula[0]).mean(axis=0)
    return np.array([v / np.linalg.norm(v) for v in (horizontal, vertical)])


def detectar_rejilla(imagen, previa):
    tono, saturacion, _ = np.moveaxis(cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV), -1, 0)
    verde = ((tono >= 44) & (tono < 85) & (saturacion > 110)).astype(np.uint8) * 255
    ok, esquinas = cv2.findChessboardCornersSB(verde, (7, 7), cv2.CALIB_CB_ACCURACY)
    if not ok:
        raise RuntimeError("Fija: necesito ver la cuadrícula completa y el tablero vacío")
    reticula = esquinas.reshape(7, 7, 2)
    referencia = ejes(previa)
    reticula = min((np.rot90(reticula, k) for k in range(4)),
                   key=lambda candidatos: np.linalg.norm(ejes(candidatos) - referencia))
    if np.any(np.sum(ejes(reticula) * referencia, axis=1) < .85):
        raise RuntimeError("Fija: la orientación difiere de la calibración anterior; revisa el montaje")
    return np.ascontiguousarray(reticula)


def comprobar_tablero_vacio(imagen, reticula):
    _, H = centers(reticula)
    bordes = np.array([[[-1., -1.], [7., -1.], [7., 7.], [-1., 7.]]])
    pixeles = cv2.perspectiveTransform(bordes, H)[0]
    limite = np.array(imagen.shape[1::-1]) - 12
    if np.any(pixeles < 12) or np.any(pixeles > limite):
        raise RuntimeError("Fija: las cuatro esquinas exteriores deben quedar dentro de la imagen con margen")
    lado = 24
    origen = np.array([[lado, 0, lado], [0, lado, lado], [0, 0, 1]])
    plano = cv2.warpPerspective(imagen, origen @ np.linalg.inv(H), (8 * lado, 8 * lado))
    h, s, v = np.moveaxis(cv2.cvtColor(plano, cv2.COLOR_BGR2HSV), -1, 0)
    verde = (h >= 44) & (h < 85) & (s > 110) & (v > 75)
    amarillo = (h >= 10) & (h < 43) & (s > 80) & (v > 75)
    zona = (verde | amarillo).reshape(8, lado, 8, lado)[:, 7:-7, :, 7:-7]
    if np.any(zona.mean(axis=(1, 3)) < .85):
        raise RuntimeError("Fija: detecto piezas, sombras fuertes o reflejos. Despeja el tablero")


def recalibrar(carpeta, cfg):
    previa = np.load(carpeta / "lattice_fija_px.npy")
    fotos, reticulas = [], []
    anterior = None
    for _ in range(9):
        imagen, jpeg = foto("fixed")
        if jpeg != anterior:
            reticula = detectar_rejilla(imagen, previa)
            comprobar_tablero_vacio(imagen, reticula)
            if reticulas and np.max(np.linalg.norm(reticula - reticulas[0], axis=2)) > 2.:
                raise RuntimeError("Fija: el encuadre cambió durante la captura")
            fotos.append(imagen)
            reticulas.append(reticula)
            if len(fotos) == 3:
                break
        anterior = jpeg
        time.sleep(.2)
    if len(fotos) != 3:
        raise RuntimeError("Fija: faltan tres imágenes nuevas del tablero vacío")
    imagen = np.median(fotos, axis=0).astype(np.uint8)
    reticula = np.median(reticulas, axis=0).astype(np.float32)
    T, resumen, _ = pose_fija(imagen, reticula, cfg)
    datos = dict(resumen, mundo_camara=T.tolist(), reticula_px=reticula.tolist(),
                 top_z_m=cfg["board"]["top_z_m"])
    # Las referencias antiguas siguen disponibles hasta terminar todas las comprobaciones.
    fondo = carpeta / "tablero_vacio.tmp.png"
    rejilla = carpeta / "lattice_fija_px.tmp.npy"
    pose = carpeta / "calibracion_fija.tmp.json"
    if not cv2.imwrite(str(fondo), imagen):
        raise RuntimeError("Fija: no se pudo guardar el fondo vacío")
    np.save(rejilla, reticula)
    pose.write_text(json.dumps(datos, indent=2) + "\n")
    fondo.replace(carpeta / "tablero_vacio.png")
    rejilla.replace(carpeta / "lattice_fija_px.npy")
    pose.replace(carpeta / "calibracion_fija.json")
    return resumen["reproyeccion_rms_px"]
