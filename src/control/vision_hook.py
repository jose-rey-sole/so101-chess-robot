"""Gancho de realimentacion EXTERNA de la pose de la punta (TCP). Es lo que cierra el lazo "de verdad".

Los encoders del STS3215 solo dicen en que angulo cree estar cada servo; si el cero esta mal calibrado,
hay holgura o flexion de los eslabones impresos, la FK por encoders tiene error (cm). Una camara que ve la punta
(o la pieza) mide el error real. En simulacion esto se emula con la verdad + ruido (--mode closed_loop_vision).

Implementa `TcpEstimator.estimate()` con tu camara fija sobre el tablero (parametros cam_* de Fusion:
lente a 350 mm sobre el tablero, mirando hacia abajo, en x=0,y=210 mm). Ideas, de menos a mas esfuerzo:
  1. Un marcador ArUco pequeno pegado al gripper (cv2.aruco) -> pose 6D respecto a los marcadores fijos del tablero
     (los 8 marcadores de 25 mm del CAD, 05_Marcadores_ArUco) -> TCP en el marco del mundo.
  2. Detectar la pieza objetivo en la imagen y servo-visual: mover el TCP hasta que pieza y pinza coincidan en la imagen.
  3. Camara en muneca (wrist_cam): ver la pieza durante la aproximacion (eye-in-hand).
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class TcpEstimator(ABC):
    @abstractmethod
    def estimate(self) -> np.ndarray | None:
        """Posicion del TCP en el marco del mundo [m] (3,), o None si no hay deteccion valida este ciclo."""


class NoVision(TcpEstimator):
    def estimate(self):
        return None
