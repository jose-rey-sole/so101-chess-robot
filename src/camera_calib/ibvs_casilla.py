"""Mide el centro de una casilla desde la muñeca sin seguir la silueta de la pieza."""
from dataclasses import dataclass
import json

import cv2
import numpy as np


@dataclass
class MedidaCasilla:
    esquinas: int
    rms_px: float
    centro_px: np.ndarray
    eje_px: np.ndarray
    correccion_mm: np.ndarray
    camara_tablero: np.ndarray


def proyectar(puntos, R, t, K, D):
    return cv2.projectPoints(np.asarray(puntos, dtype=float), cv2.Rodrigues(R)[0], t, K, D)[0].reshape(-1, 2)


class IBVSCasilla:
    """Medición experimental. La aplicación de la corrección requiere un anclaje físico verificado."""

    def __init__(self, tablero, K, D, camara_tcp):
        self.tablero = tablero
        self.K, self.D = K, D
        # El centro físico entre pads debe sustituir este valor al validar el anclaje.
        self.centro_camara = np.asarray(camara_tcp, dtype=float)[:3, 3]
        x = np.array([tablero.square_center(f + "4")[0] for f in "abcdefgh"])
        y = np.array([tablero.square_center("d" + str(n))[1] for n in range(1, 9)])
        xx, yy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2)
        self.tabla = np.stack((xx, yy, np.full_like(xx, tablero.top_z)), axis=-1).reshape(-1, 3)

    @classmethod
    def desde_calibracion(cls, tablero, archivo):
        from localize_platform import load_intrinsics

        datos = json.loads(archivo.read_text())
        transformacion = np.asarray(datos["T_camera_tcp"], dtype=float)
        centro = np.asarray(datos["centro_camara_mm"], dtype=float) / 1000.
        if (transformacion.shape != (4, 4) or not np.isfinite(transformacion).all()
                or not np.allclose(transformacion[3], [0, 0, 0, 1])
                or centro.shape != (3,) or not np.isfinite(centro).all()
                or np.linalg.norm(centro - transformacion[:3, 3]) > .02):
            raise ValueError("IBVS: calibración muñeca-pinza inválida")
        K, D, *_ = load_intrinsics("wrist")
        estimador = cls(tablero, K, D, transformacion)
        estimador.centro_camara = centro
        return estimador, transformacion, datos.get("preagarres", {})

    def asociar(self, imagen, R, t, *, umbral_verde=None):
        previsto = proyectar(self.tabla, R, t, self.K, self.D)
        offsets = .004 * np.array([[1., 1., 0.], [-1., 1., 0.], [-1., -1., 0.], [1., -1., 0.]])
        alrededor = proyectar((self.tabla[:, None, :] + offsets).reshape(-1, 3), R, t, self.K, self.D)
        alrededor = alrededor.reshape(-1, 4, 2) - previsto[:, None, :]

        h, s, v = np.moveaxis(cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV), -1, 0)
        cromatico = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)[..., 1]
        # Con luz cálida el verde puede salir del intervalo HSV. Su contraste
        # en el eje verde-rojo sigue separándolo de las casillas amarillas.
        tono_verde = (h >= 48) & (h < 108) if umbral_verde is None else cromatico < umbral_verde
        verde = tono_verde & (s > 65) & (v > 48)
        amarillo = ((h < 31) | (h > 164)) & (s > 60) & (v > 56)
        if umbral_verde is not None:
            amarillo &= ~verde
        esquinas = cv2.goodFeaturesToTrack(verde.astype(np.uint8) * 255, 240, .01, 12, blockSize=9)
        if esquinas is None:
            return None
        candidatas = esquinas.reshape(-1, 2)
        complementos = np.zeros(verde.shape, dtype=np.uint8)
        complementos[verde] = 1
        complementos[amarillo] = 2
        alto, ancho = verde.shape
        if umbral_verde is not None:
            # El borde del tablero puede quedar más lejos de la proyección
            # inicial. Buscar hasta media casilla conserva la etiqueta.
            sx, sy = self.tablero.sqx, self.tablero.sqy
            pasos = np.array([[sx, 0., 0.], [-sx, 0., 0.], [0., sy, 0.], [0., -sy, 0.]])
            vecinos = proyectar((self.tabla[:, None, :] + pasos).reshape(-1, 3), R, t, self.K, self.D)
            separacion = np.linalg.norm(vecinos.reshape(-1, 4, 2) - previsto[:, None, :], axis=2)
            radios = np.minimum(80., .5 * separacion.min(axis=1))
        else:
            radios = np.minimum(60., 2.6 * np.linalg.norm(alrededor, axis=2).mean(axis=1))
        usadas, objeto, medida = set(), [], []
        for punto, pixel, cuadrantes, radio in zip(self.tabla, previsto, alrededor, radios):
            distancias = np.linalg.norm(candidatas - pixel, axis=1)
            for j in np.argsort(distancias):
                if distancias[j] > radio:
                    break
                if j in usadas:
                    continue
                muestra = np.rint(candidatas[j] + cuadrantes).astype(int)
                if np.any(muestra < 0) or np.any(muestra >= [ancho, alto]):
                    continue
                a, b, c, d = complementos[muestra[:, 1], muestra[:, 0]]
                if a and b and a == c and b == d and a != b:
                    usadas.add(j)
                    objeto.append(punto)
                    medida.append(candidatas[j])
                    break
        if len(objeto) < 6:
            return None
        # Refina el cruce de dos bordes, en vez de usar el vértice interior de una mancha verde.
        medidas = np.asarray(medida, dtype=np.float32)
        inicial = medidas.copy()
        cv2.cornerSubPix(cromatico, medidas, (12, 12), (-1, -1),
                         (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, .02))
        estables = np.linalg.norm(medidas - inicial, axis=1) <= 13.
        if estables.sum() < 6:
            return None
        return np.asarray(objeto)[estables], medidas[estables]

    def medir(self, imagen, casilla, camara_tablero):
        T = np.asarray(camara_tablero, dtype=float)
        # La segunda banda cubre el verde más pálido bajo la luz del borde.
        for umbral in (None, 126, 132):
            coincidencias = self.asociar(imagen, T[:3, :3], T[:3, 3], umbral_verde=umbral)
            if coincidencias is not None:
                medida = self._ajustar_pose(*coincidencias, T, casilla, imagen.shape[:2][::-1])
                if medida is not None:
                    return medida
        return None

    def _ajustar_pose(self, obj, uv, T, casilla, tam_imagen):
        sin_distorsion = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.D, P=self.K).reshape(-1, 2)
        _, inliers = cv2.findHomography(obj[:, :2], sin_distorsion, cv2.RANSAC, 4.5)
        if inliers is None or inliers.sum() < max(6., .6 * len(obj)):
            return None
        idx = inliers.ravel().astype(bool)
        obj, uv = obj[idx], uv[idx]
        if min(np.ptp(obj[:, :2], axis=0)) < min(self.tablero.sqx, self.tablero.sqy) * 1.8:
            return None
        ok, rvec, tvec = cv2.solvePnP(obj, uv, self.K, self.D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj, uv, self.K, self.D, rvec, tvec)
        R, t = cv2.Rodrigues(rvec)[0], tvec.ravel()
        arriba = (-R.T @ t)[2] > self.tablero.top_z
        rms = float(np.sqrt(np.mean(np.sum((proyectar(obj, R, t, self.K, self.D) - uv)**2, axis=1))))
        coseno = (np.trace(T[:3, :3].T @ R) - 1.) / 2.
        if not arriba or rms > 3. or coseno < np.cos(np.radians(10.)):
            return None
        centro = self.tablero.square_center(casilla)
        # Rectificamos el punto directamente bajo el centro físico de los dedos.
        bajo_eje = R.T @ (self.centro_camara - t)
        bajo_eje[2] = centro[2]
        uv_casilla, uv_eje = proyectar([centro, bajo_eje], R, t, self.K, self.D)
        if (not np.isfinite([uv_casilla, uv_eje]).all() or np.any(uv_casilla < 0)
                or np.any(uv_casilla >= tam_imagen)):
            return None
        # La derivada de la propia cámara convierte el error de imagen en un paso XY.
        referencia = proyectar([bajo_eje + [0.001, 0, 0], bajo_eje + [0, 0.001, 0]], R, t, self.K, self.D)
        J = (referencia - uv_eje).T
        if not np.isfinite(J).all() or np.linalg.cond(J) > 4:
            return None
        delta_mm = np.linalg.solve(J, uv_casilla - uv_eje)
        ajuste = np.eye(4)
        ajuste[:3, :3], ajuste[:3, 3] = R, t
        return MedidaCasilla(len(obj), rms, uv_casilla, uv_eje, delta_mm, ajuste)
