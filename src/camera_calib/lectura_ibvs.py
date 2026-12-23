"""Esperar evidencia visual estable despues de un movimiento, sin mover motores."""
import time
import numpy as np

class LecturaIBVSInestable(RuntimeError):
    """La observación visual no produjo una corrección utilizable."""


def medir_en_ventana(capturar, medir, *, segundos=1., guardar=lambda *_: None,
                     min_coherentes=1, espera_minima=None, referencia="retícula",
                     reloj=time.monotonic, dormir=time.sleep):
    """Devuelve la mediana del grupo de lecturas válidas más consistente."""
    inicio = reloj()
    fin = inicio + segundos
    vistos = set()
    candidatos = []

    def grupo_coherente():
        if len(candidatos) < min_coherentes:
            return None
        centros = np.array(candidatos)
        distancias = np.linalg.norm(centros[:, None] - centros[None, :], axis=2)
        cercanos = distancias <= .0015
        mediana = np.median(centros, axis=0)
        indice = max(range(len(centros)),
                     key=lambda i: (cercanos[i].sum(), -np.linalg.norm(centros[i] - mediana)))
        grupo = centros[cercanos[indice]]
        if len(grupo) >= min_coherentes and (min_coherentes == 1 or 2 * len(grupo) > len(centros)):
            return grupo
        return None

    while (restante := fin - reloj()) > 0.:
        try:
            imagen, jpeg = capturar(min(.20, restante))
        except (OSError, RuntimeError):
            pass
        else:
            if jpeg not in vistos:
                vistos.add(jpeg)
                centro = medir(imagen)
                guardar(len(vistos), imagen, centro)
                if centro is not None and np.isfinite(centro).all():
                    candidatos.append(np.asarray(centro, float))
                    if espera_minima is not None and reloj() - inicio >= espera_minima:
                        grupo = grupo_coherente()
                        if grupo is not None:
                            return np.median(grupo, axis=0), len(grupo)
        dormir(max(0., min(.08, fin - reloj())))
    grupo = grupo_coherente()
    if grupo is None:
        raise LecturaIBVSInestable(
            f"IBVS: {referencia} sin {min_coherentes} lecturas coherentes en {segundos:g} s "
            f"({len(candidatos)} válidas de {len(vistos)} imágenes nuevas)"
        )
    return np.median(grupo, axis=0), len(grupo) if min_coherentes > 1 else len(candidatos)


def medir_estable(capture,measure,*,timeout_s=3.,save=lambda *_:None,clock=time.monotonic,sleep=time.sleep):
    deadline=clock()+timeout_s;previous=None;valid=[];i=0
    while clock()<deadline:
        try:image,jpeg=capture()
        except (OSError,RuntimeError):
            valid=[];sleep(.1);continue
        if jpeg==previous:sleep(.08);continue
        previous=jpeg;error=measure(image);save(i,image,error);i+=1
        if error is None or not np.isfinite(error).all():valid=[]
        else:
            valid.append(np.asarray(error,float));valid=valid[-3:]
            if len(valid)==3 and np.max(np.ptp(valid,axis=0))<=.001:
                return np.median(valid,axis=0)
        sleep(.12)
    raise LecturaIBVSInestable('IBVS: no hay tres lecturas nuevas consistentes')
