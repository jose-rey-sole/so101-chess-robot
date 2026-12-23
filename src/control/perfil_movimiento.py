"""Perfiles de transito puros, sin hardware ni dependencias de la partida."""
import numpy as np
CUENTAS_RAD = 4096 / (2 * np.pi)
VENTANA_ESQUINAS = .20


def perfil_trapecio(S, vmax, amax, hz, suavizado=0.10):
    """Recorre las muestras S (cuentas raw, N x articulaciones) con velocidad PICO <= vmax y rampa de avance amax (rad/s, rad/s^2), perfil trapezoidal (triangular si el tramo es corto)
    La aceleracion articular en curvas se acota aparte en ruta.perfil_transito;
    con las esquinas de la velocidad suavizadas en `suavizado` s para limitar el tiron. Longitud = suma del mayor giro de cada paso (como ruta.retemporizar). -> (muestras, duracion)"""
    paso = np.abs(np.diff(S, axis=0)).max(1) / CUENTAS_RAD
    s = np.r_[0, np.cumsum(paso)]
    L = float(s[-1])
    if L < 1e-6:
        return np.array(S[:2], float), 0.0
    if L >= vmax ** 2 / amax:
        v_pico = vmax
        t_a = vmax / amax
        T = L / vmax + t_a
    else:
        v_pico = float(np.sqrt(L * amax))
        t_a = v_pico / amax
        T = 2 * t_a
    dt = 1.0 / (hz * 8)
    t = np.arange(0, T + dt, dt)
    v = np.minimum(np.minimum(t / t_a, 1.0), np.clip((T - t) / t_a, 0.0, 1.0)) * v_pico
    k = max(1, int(round(suavizado / dt)))
    v = np.convolve(v, np.hanning(k + 2)[1:-1] / np.hanning(k + 2)[1:-1].sum(), mode="full")
    pos = np.cumsum(v) * dt
    pos *= L / pos[-1]                      # la suma de v*dt debe dar exactamente L
    duracion = (len(v) - 1) * dt
    u = np.linspace(0, duracion, int(np.ceil(duracion * hz)) + 1)
    sm = np.interp(u, np.arange(len(pos)) * dt, pos)
    sm[-1] = L
    R = np.column_stack([np.interp(sm, s, S[:, j]) for j in range(S.shape[1])])
    return suavizar_juntas(R, hz, VENTANA_ESQUINAS), duracion


def suavizar_juntas(R, hz, ventana):
    """Redondea las esquinas de la ruta (donde el movimiento pasa de una articulacion a otra y la velocidad de cada una salta de golpe) con una media movil en el tiempo. Asi la orden
    es la que el servo puede seguir sin retraso y la que valida `validar`. Primer y ultimo punto quedan exactos."""
    n = int(round(ventana * hz))
    if n < 2 or len(R) < 2 * n:
        return R
    w = np.hanning(n + 2)[1:-1]
    w /= w.sum()
    pad = np.pad(R, ((n, n), (0, 0)), mode="edge")
    S = np.column_stack([np.convolve(pad[:, j], w, mode="same")[n:-n] for j in range(R.shape[1])])
    S[0], S[-1] = R[0], R[-1]
    return S

