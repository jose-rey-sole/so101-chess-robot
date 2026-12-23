"""Centra la pinza sobre el arco visible de la base de una ficha."""
import cv2
import numpy as np

from medir_destino import fit_circle_ransac


TOLERANCIA_XY_M = .002


def alineacion_valida(delta_xy, eje_cierre_xy, margen_lateral_m, *, tolerancia_m=TOLERANCIA_XY_M):
    """Comprueba el error total y la holgura que queda en el eje de cierre."""
    residual = np.linalg.norm(delta_xy)
    if residual > tolerancia_m:
        return False
    magnitud_eje = np.linalg.norm(eje_cierre_xy)
    return magnitud_eje > 1e-6 and abs(delta_xy @ eje_cierre_xy) / magnitud_eje <= margen_lateral_m


def paso_centrado_agarre(delta, anterior=None):
    """Amortigua el movimiento y reduce la ganancia cuando el residual se invierte."""
    ganancia = .45 if anterior is not None and delta @ anterior < 0 else .65
    return ganancia * delta


def medir_base(imagen, origen, lado_casilla, color, K, D, camara_tablero, centro_pinza_camara,
               *, a_altura_de_agarre=False):
    """Devuelve una corrección XY en metros si dos segmentaciones coinciden."""
    rotacion = camara_tablero[:3, :3]
    traslacion = camara_tablero[:3, 3]
    camara = -rotacion.T @ traslacion
    hacia_camara = camara[:2] - origen[:2]
    distancia = np.linalg.norm(hacia_camara)
    if camara[2] <= origen[2] or distancia < .005:
        return None
    hacia_camara /= distancia
    transversal = np.array([-hacia_camara[1], hacia_camara[0]])
    semicasilla_mm = 500. * np.asarray(lado_casilla)
    pinza = rotacion.T @ (centro_pinza_camara - traslacion)
    _, saturacion, valor = cv2.split(cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV))
    azul, verde, rojo = cv2.split(imagen)
    if color == "N":
        mascaras = ((valor < umbral) & (verde < 85) for umbral in (110, 125, 140))
    else:
        tono = (azul > 80) & (rojo.astype(np.int16) - verde > 15) & (saturacion < 168)
        mascaras = ((valor > umbral) & tono for umbral in (195, 215, 230))

    def medir_con_mascaras(mascaras):
        medidas = []
        for mascara in mascaras:
            mascara = cv2.morphologyEx(mascara.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            candidatos = []
            for contorno in contornos:
                if len(contorno) < 30 or cv2.contourArea(contorno) < 700:
                    continue
                uv = cv2.undistortPoints(contorno.astype(np.float32), K, D).reshape(-1, 2)
                rayos = np.c_[uv, np.ones(len(uv))] @ rotacion
                rayos = rayos[rayos[:, 2] < -.05]
                mundo = camara + ((origen[2] - camara[2]) / rayos[:, 2])[:, None] * rayos
                borde = (mundo[:, :2] - origen[:2]) * 1000.
                if a_altura_de_agarre:
                    # Cerca, la máscara de la ficha puede unirse con la sombra de los dedos.
                    # Ajusta el borde de la base visible dentro del entorno de la ficha.
                    arco = borde[(np.linalg.norm(borde, axis=1) < 19.) & (borde @ hacia_camara > 3.)]
                else:
                    borde = borde[np.linalg.norm(borde, axis=1) < 38.]
                    if len(borde) < 60:
                        continue
                    radial = borde @ hacia_camara
                    arco = borde[radial > np.median(radial)]
                if len(arco) < 30:
                    continue
                ajuste = fit_circle_ransac(arco, 9.5, 15.8, iters=120, tol=1.)
                if ajuste is None:
                    continue
                centro, radio, inliers, total = ajuste
                if not (9.5 <= radio <= 15.8 and inliers >= 25 and inliers / total >= .58):
                    continue
                if np.any(np.abs(centro) >= semicasilla_mm):
                    continue
                if a_altura_de_agarre and np.linalg.norm(centro) > 6.:
                    continue
                sobre_circulo = np.abs(np.linalg.norm(arco - centro, axis=1) - radio) < 1.
                if sobre_circulo.sum() < 25:
                    continue
                puntos = arco[sobre_circulo]
                ancho = np.ptp(puntos @ transversal) if a_altura_de_agarre else np.max(np.ptp(puntos, axis=0))
                if ancho >= 12.:
                    candidatos.append(centro)
            if len(candidatos) == 1:
                medidas.append(candidatos[0])

        if len(medidas) < 2:
            return None
        centros = np.asarray(medidas)
        if np.max(np.linalg.norm(centros[:, None] - centros[None, :], axis=2)) > 1.5:
            return None
        return np.median(centros, axis=0)

    centro = medir_con_mascaras(mascaras)
    if centro is None and color == "N":
        # Con luz cálida, el detector de oscuridad puede unir la ficha con la
        # madera o con la sombra rojiza de un dedo. Conserva la base neutra.
        diferencia_rojo_verde = rojo.astype(np.int16) - verde
        oscuro = (valor < 125) & (verde < 95)
        centro = medir_con_mascaras(oscuro & (diferencia_rojo_verde < umbral)
                                   for umbral in (28, 36, 44))
    if centro is None:
        return None
    return origen[:2] + centro / 1000. - pinza[:2]
