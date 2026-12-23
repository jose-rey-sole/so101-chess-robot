"""Datos grabados en el robot, simulador rapido por junta y medidas de error y de vibracion."""
import ctypes
import glob
import json
import sys
from math import factorial
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dinamica"))
import curso as K                     # noqa: E402
import pinocchio as pin               # noqa: E402
from control_run import a_rad         # noqa: E402

NOMBRES = ["a", "Td", "J", "B", "F", "G", "o", "delta", "Du", "S", "vs", "zm"]
LO = np.array([np.radians(0.5), 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, np.radians(0.1), -2.0, 0.0, 0.02, 0.0])
HI = np.array([np.radians(4.0), 0.10, 0.20, 5.0, 1.0, 1.5, 0.5, np.radians(3.0), 3.0, 2.0, 1.0, np.radians(2.0)])
# los cortes de e8 y una de cada cinco jugadas quedan SIN usar en el ajuste
CORTES_EXAMEN = ("034922", "035245")

_c = ctypes.CDLL(str(AQUI / "modelo.so"))
_d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_c.simular.argtypes = [_d, _d, _d, _d, ctypes.c_int, ctypes.c_double, _d, _d]


def simular(D, j, p):
    out = np.empty(len(D["q"]))
    _c.simular(D["u"][:, j].copy(), D["M"][:, j].copy(), D["ext"][:, j].copy(), D["g"][:, j].copy(), len(out), float(D["q"][0, j]),
               np.ascontiguousarray(p, np.float64), out)
    return out


def _filtrar(x, d=0, ventana=21):
    m = ventana // 2
    coef = np.linalg.pinv(np.vander(np.arange(-m, m + 1) * 0.01, 4, increasing=True))[d] * factorial(d)
    return np.array([np.convolve(np.pad(x[:, j], m, mode="edge"), coef[::-1], mode="valid") for j in range(x.shape[1])]).T


def rapida(x):
    """Parte que cambia en menos de 0,3 s (la que mira el freno de vibracion)."""
    n = np.ones(31) / 31
    return x - np.array([np.convolve(np.pad(x[:, j], 15, mode="edge"), n, mode="valid") for j in range(x.shape[1])]).T


def cargar():
    archivos = sorted(glob.glob(str(Path(__file__).resolve().parents[2] / "calibrado/partidas/20261208_*/curso_fino_*.npz"))
                      + glob.glob(str(Path(__file__).resolve().parents[2] / "aprendizaje/datos/e8_2*/curso_fino_*.npz")), key=lambda f: Path(f).stat().st_mtime)
    medicion = sorted(glob.glob(str(Path(__file__).resolve().parents[2] / "aprendizaje/datos/excita_*/*/exc.npz")))       # solo para ajustar
    modelo, datos = K.model, K.model.createData()
    salida = []
    for f in archivos + medicion:
        x = np.load(f)
        if len(x["k"]) < 200:
            continue
        q = np.array([a_rad(a) for a in x["lectura"][:, :, 0]]); u = np.array([a_rad(a) for a in x["orden"]])
        qf, v, a = _filtrar(q), _filtrar(q, 1), _filtrar(q, 2)
        n = len(q)
        M, ext, g = np.empty((n, 5)), np.empty((n, 5)), np.empty((n, 5))
        Q, V, A = pin.neutral(modelo), np.zeros(modelo.nv), np.zeros(modelo.nv)
        for k in range(n):
            Q[K.IQ], V[K.IV], A[K.IV] = qf[k], v[k], a[k]
            Mk = pin.crba(modelo, datos, Q)
            M[k] = np.diag(Mk)[K.IV]
            ext[k] = pin.rnea(modelo, datos, Q, V, A)[K.IV] - M[k] * a[k]
            g[k] = pin.computeGeneralizedGravity(modelo, datos, Q)[K.IV]
        salida.append(dict(nombre=Path(f).parent.name[-15:], q=q, u=u, M=M, ext=ext, g=np.abs(g), medicion=f in medicion))
    resto = [i for i, D in enumerate(salida) if not D["nombre"].endswith(CORTES_EXAMEN) and not D["medicion"]]
    examen = set(resto[2::5]) | {i for i, D in enumerate(salida) if D["nombre"].endswith(CORTES_EXAMEN)}
    return [D for i, D in enumerate(salida) if i not in examen], [salida[i] for i in sorted(examen)]


def punta_mm(D, dq):
    """error de juntas -> mm en la punta"""
    R = K.Rigido()
    J = [R.punta(D["q"][k], np.zeros(5))[2] for k in range(0, len(dq), 10)]
    return np.array([np.linalg.norm(J[k // 10] @ dq[k]) for k in range(len(dq))]) * 1000


def medidas(juego, predecir):
    """-> error medio y p95 de la punta (mm), y cuanto acierta la vibracion en ventanas de 0,5 s."""
    err, real, sim = [], [], []
    for D in juego:
        qs = predecir(D)
        err.append(punta_mm(D, qs - D["q"]))
        r, s = punta_mm(D, rapida(D["q"])), punta_mm(D, rapida(qs))
        for i in range(0, len(r) - 49, 50):
            real.append(np.sqrt((r[i:i + 50] ** 2).mean())); sim.append(np.sqrt((s[i:i + 50] ** 2).mean()))
    err, real, sim = np.concatenate(err), np.array(real), np.array(sim)
    fuerte = real >= np.percentile(real, 90)
    return dict(error_medio_mm=float(err.mean()), error_p95_mm=float(np.percentile(err, 95)),
                vib_real_mm=float(real.mean()), vib_sim_mm=float(sim.mean()), correlacion=float(np.corrcoef(real, sim)[0, 1]),
                peores_detectadas=float((sim[fuerte] >= np.percentile(sim, 75)).mean()))
