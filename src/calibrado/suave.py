"""Ley SIN realimentacion continua: orden = referencia + lo que el modelo dinamico dice que hay que adelantar
(peso, inercia, friccion), calculado solo con la referencia. No puede oscilar por si misma.
Con el brazo ya quieto corrige hasta 2 veces lo que falte segun los encoders (mirar y mover, no un lazo continuo)."""
import json

import numpy as np

import curso as K
import curso_run as R

RAMPA, ESPERA = 40, 60                       # muestras (10 ms)


class EnReposo:
    """Con la referencia quieta, mide lo que falta y lo suma a la orden en rampa (hasta 2 veces). Al arrancar se retira."""

    def __init__(self):
        self.corr, self.meta, self.paso_corr = np.zeros(5), np.zeros(5), np.zeros(5)
        self.quieto = self.veces = 0
        self.lect = []

    def __call__(self, qd, vd, qm):
        self.lect = (self.lect + [qm])[-15:]
        if np.abs(vd).max() < 1e-4:
            self.quieto += 1
            if self.quieto >= ESPERA and self.veces < 2:
                falta = qd - np.mean(self.lect, axis=0)
                self.meta = np.clip(self.meta + np.where(np.abs(falta) > 1.5 * K.CUENTA, falta, 0.0), -np.radians(3), np.radians(3))
                self.paso_corr = (self.meta - self.corr) / RAMPA
                self.veces += 1
                self.quieto = 0
        else:                                              # al arrancar de nuevo, la correccion se retira suave
            if self.quieto or self.veces:
                self.meta = np.zeros(5)
                self.paso_corr = -self.corr / (2 * RAMPA)
            self.quieto = self.veces = 0
        nuevo = self.corr + self.paso_corr
        self.corr = np.where(np.abs(self.meta - self.corr) <= np.abs(self.paso_corr), self.meta, nuevo)
        return self.corr


class SinLazo:
    def __init__(self, ref):
        self.r, self.R, self.reposo = ref, K.Rigido(), EnReposo()

    def paso(self, k, qm):
        r, R, M0 = self.r, self.R, K.M0
        qd, vd, ad, s = r["q"][k], r["v"][k], r["a"][k], r["s"][k]
        grav = R.g(qd)
        tau = (R.M(qd) + np.diag(M0["J"])) @ ad + R.nle(qd, vd) + M0["B"] * vd + (M0["F"] + M0["G"] * np.abs(grav)) * s + M0["o"]
        corr = self.reposo(qd, vd, qm)
        adel = min(k + int(round(M0["Td"].mean() / K.DT)), len(r["q"]) - 1)
        entra = min(1.0, k / 80)                           # la compensacion entra de a poco al arrancar (sin tiron)
        return np.clip(r["q"][adel] + entra * M0["a"] * tau + corr, qd - K.LIM, qd + K.LIM)


class SlotineFino:
    """Slotine-Li completo (kd y adaptacion al 100 %, lambda a la mitad) + correccion final con el brazo quieto.
    Barrido en el robot 7-dic: punta 0,96 -> 0,71 mm de temblor; filtro de velocidad fuerte y aceleracion suave EMPEORAN."""

    def __init__(self, slotine, ref):
        self.slotine, self.r, self.reposo = slotine, ref, EnReposo()

    def paso(self, k, qm):
        qd = self.r["q"][k]
        u = self.slotine.paso(k, qm) + self.reposo(qd, self.r["v"][k], qm)
        return np.clip(u, qd - K.LIM, qd + K.LIM)


def instalar():
    """Hace que curso_run.ejecutar entienda los tipos "sinlazo" y "fino"."""
    original = K.Control
    gan = json.loads((R.AQUI / "curso_final.json").read_text())["ganancias"]["slotine|hibrido"]

    def fabrica(tipo, modo, ref, g):
        if tipo == "sinlazo":
            return SinLazo(ref)
        if tipo == "fino":
            return SlotineFino(original("slotine", modo, ref, {**gan, "lam": gan["lam"] * 0.5}), ref)
        return original(tipo, modo, ref, g)

    K.Control = fabrica
    # mas amortiguamiento en el servo (D 32 -> 48): en el barrido del 8-dic temblo algo menos al bajar sin perder llegada
    R.REGISTROS = [(a, n, 48 if a == 22 else val) for a, n, val in R.REGISTROS]
    # modelo reidentificado con estos ajustes (8-dic): picos de seguimiento p95 3,1 -> 2,6 mm. Sustituye al anterior entero,
    # incluida la duplicacion de la blandura de la base que hacen los ejecutores antes de llamar aqui.
    nuevo = R.AQUI / "modelo_p10d48.json"
    if nuevo.exists() and json.loads(nuevo.read_text()).get("adoptado"):
        p = json.loads(nuevo.read_text())["parametros"]
        m = {k: np.array([p[a][k] for a in K.ARM]) for k in p[K.ARM[0]]}
        m["J"] = np.maximum(m["J"], K.J_PISO)
        K.M0 = m
