"""Característica visual y Jacobiano local para un peón negro visto desde arriba."""
import cv2
import numpy as np


def medir_peon(imagen, cerca_px):
    """Devuelve un centroide y su área, o None si la silueta no está aislada."""
    if imagen.shape[:2] != (720, 1280):
        raise ValueError("Se requiere una imagen de muñeca de 1280 × 720")
    u, v = np.rint(cerca_px).astype(int)
    x0, x1 = max(0, u - 145), min(1280, u + 145)
    y0, y1 = max(0, v - 145), min(720, v + 145)
    zona = cv2.cvtColor(imagen[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    if min(zona.shape[:2]) < 200:
        return None
    mascara = (zona[..., 2] < 61).astype(np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, _, stats, centros = cv2.connectedComponentsWithStats(mascara)
    candidatos = []
    for k in range(1, n):
        x, y, ancho, alto, area = stats[k]
        if x <= 1 or y <= 1 or x + ancho >= x1 - x0 - 1 or y + alto >= y1 - y0 - 1:
            continue
        if not (5000 <= area <= 28000 and 75 <= ancho <= 210 and 80 <= alto <= 230):
            continue
        if area / (ancho * alto) < .43:
            continue
        uv = centros[k] + [x0, y0]
        if np.linalg.norm(uv - [u, v]) <= 65:
            candidatos.append((uv, int(area)))
    return candidatos[0] if len(candidatos) == 1 else None


def ajustar_jacobiano(referencia, muestras):
    """Ajusta d[píxeles] / d[mm medidos en la base] para una altura fija."""
    base = np.asarray(referencia["tcp_mm"][:2])
    uv0 = np.asarray(referencia["uv"])
    xy = np.asarray([m["tcp_mm"][:2] for m in muestras]) - base
    pixeles = np.asarray([m["uv"] for m in muestras]) - uv0
    if np.linalg.matrix_rank(xy) < 2 or np.linalg.cond(xy) > 4:
        raise ValueError("Desplazamientos de calibración insuficientes en XY")
    J = np.linalg.lstsq(xy, pixeles, rcond=None)[0].T
    escalas = np.linalg.svd(J, compute_uv=False)
    if escalas[-1] < 2 or escalas[0] > 18 or np.linalg.cond(J) > 4:
        raise ValueError("Jacobiano visual fuera del rango local")
    return J


def error_visual_mm(jacobiano, uv, uv_objetivo):
    """Movimiento XY propuesto para anular la diferencia en la imagen."""
    return np.linalg.solve(jacobiano, np.asarray(uv_objetivo) - np.asarray(uv))


def cargar_modelo(path, casilla, *, transferir=False):
    import json

    modelo = json.loads(path.read_text())
    if (not transferir and modelo.get("casilla") != casilla) or not 0 <= modelo.get("validacion_independiente_mm", float("inf")) <= 1.5:
        raise ValueError(f"Falta un Jacobiano visual validado para {casilla}")
    J = np.asarray(modelo["jacobiano_px_mm"], dtype=float)
    if J.shape != (2, 2) or not np.isfinite(J).all() or np.linalg.cond(J) > 4:
        raise ValueError("Jacobiano visual inválido")
    return modelo["referencia"], J
