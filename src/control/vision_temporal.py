"""Evidencia de cambios por casilla a partir de dos imágenes de la cámara fija."""
import chess
import cv2
import numpy as np


class CambiosTablero:
    def __init__(self, reticula, antes):
        cuadricula = np.array([(x, y) for y in range(1, 8) for x in range(1, 8)], np.float32)
        self.homografia, _ = cv2.findHomography(reticula.reshape(49, 2), 32 * cuadricula)
        if self.homografia is None:
            raise ValueError("la retícula no permite rectificar el tablero")
        self.forma = antes.shape
        self.antes = self.rectificar(antes)

    def rectificar(self, imagen):
        plana = cv2.warpPerspective(imagen, self.homografia, (256, 256))
        return cv2.GaussianBlur(plana, (3, 3), 0).astype(np.int16)

    def medir(self, despues):
        if despues.shape != self.forma:
            return {}
        diferencia = self.rectificar(despues) - self.antes
        # El cambio de exposición común a gran parte del tablero se resta por canal.
        ajuste = np.median(diferencia[::4, ::4], axis=(0, 1))
        if np.max(np.abs(ajuste)) > 30:
            return {}
        distintos = np.max(np.abs(diferencia - ajuste), axis=2) >= 24
        celdas = distintos.reshape(8, 32, 8, 32)[:, 6:-6, :, 6:-6].mean(axis=(1, 3))
        return {f"{archivo}{8 - rango}": float(celdas[rango, columna])
                for rango in range(8) for columna, archivo in enumerate("abcdefgh")}


def inferir_cambio(tablero, cambios, ocupacion, ignorar=()):
    """Exige confirmación de la ocupación en todas las casillas de la jugada."""
    if not cambios:
        return None
    ignorar = set(ignorar)

    def color(pieza):
        return None if pieza is None else "B" if pieza.color else "N"

    candidatos = []
    antes = tablero.piece_map()
    notorios = {chess.parse_square(sq) for sq, valor in cambios.items() if valor >= .38 and sq not in ignorar}
    if len(notorios) > 12:
        return None
    for jugada in tablero.legal_moves:
        siguiente = tablero.copy(stack=False)
        siguiente.push(jugada)
        despues = siguiente.piece_map()
        tocadas = {sq for sq in antes.keys() | despues.keys() if antes.get(sq) != despues.get(sq)}
        afectadas = {chess.square_name(sq) for sq in tocadas}
        if afectadas & ignorar:
            continue
        if any(cambios[sq] < .22 for sq in afectadas):
            continue
        if any(ocupacion[chess.square_name(sq)] != color(despues.get(sq)) for sq in tocadas):
            continue
        # En vista oblicua una pieza alta también modifica píxeles de su vecina.
        # Solo toleramos ese cambio si la ocupación de la vecina sigue coincidiendo.
        if any(min(chess.square_distance(sq, t) for t in tocadas) > 1
               or ocupacion[chess.square_name(sq)] != color(antes.get(sq)) for sq in notorios - tocadas):
            continue
        candidatos.append(jugada)
    return candidatos[0] if len(candidatos) == 1 else None
