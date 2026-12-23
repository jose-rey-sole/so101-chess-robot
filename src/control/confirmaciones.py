"""Confirmaciones de ejecucion, sin hardware: contacto no equivale a pieza retenida."""
import time

PLAN_NO_DISPONIBLE = 10


def confirmar_cierre(start,final,target,contact):
    if final is None:
        raise RuntimeError('grasp_failed: lectura final de pinza ausente; no transporto')
    if abs(final-target)<20:
        raise RuntimeError('grasp_failed: pinza llego al cierre vacio; no transporto')
    if not contact or abs(final-start)<40:
        raise RuntimeError('grasp_failed: no hay contacto confirmado durante el cierre; no transporto')


def confirmar_tablero(expected,capture,classify,*,timeout_s=8.,clock=time.monotonic,sleep=time.sleep):
    """Tres fotografias nuevas iguales a la posicion prevista, sin corregir el FEN a ciegas."""
    _, image = confirmar_posiciones((expected,), capture, classify, timeout_s=timeout_s, clock=clock, sleep=sleep)
    return image


def confirmar_posiciones(posiciones, capture, classify, *, timeout_s=8., clock=time.monotonic, sleep=time.sleep):
    """Devuelve la posición que coincide en tres imágenes distintas consecutivas."""
    deadline = clock() + timeout_s
    anterior_jpeg, anterior_indice, estable = None, None, 0
    diferencia = {}
    ultimo_error = None
    while clock() < deadline:
        try:
            image, jpeg = capture()
            if jpeg == anterior_jpeg:
                sleep(.1)
                continue
            anterior_jpeg = jpeg
            observada = classify(image)
        except (OSError, RuntimeError) as exc:
            estable = 0
            ultimo_error = str(exc)
            sleep(.15)
            continue
        ultimo_error = None
        comparaciones = [
            {sq: (valor, observada.get(sq)) for sq, valor in posicion.items() if valor != observada.get(sq)}
            for posicion in posiciones
        ]
        indice, diferencia = min(enumerate(comparaciones), key=lambda item: len(item[1]))
        estable = (estable + 1 if indice == anterior_indice else 1) if not diferencia else 0
        anterior_indice = indice
        if estable >= 3:
            return indice, image
        sleep(.15)
    raise RuntimeError(f'Jugada sin confirmar en tablero: {ultimo_error or diferencia or "faltan imagenes nuevas"}; no actualizo FEN ni elijo otra jugada')
