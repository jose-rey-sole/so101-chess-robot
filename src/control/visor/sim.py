"""Backend simulado: reemplaza al brazo y a la cámara para probar el visor sin hardware.
Interfaz que debe cumplir también el backend real (Fase 2):
    modo, telemetria(), leer_jugada_humana(board, pendiente), ejecutar(board, move, pasos, esperar), reposo()
"""
import math, random, threading, time
import chess

FASES = [("Aproximación", 2.5, 0), ("Hover", 1.7, 0), ("Descenso", 2.2, 1), ("Agarre", 1.2, 1),
         ("Ascenso", 1.6, 2), ("Transporte", 3.0, 2), ("Suelta", 1.8, 3), ("Vuelta", 1.8, 4)]
JOINTS = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll", "gripper"]
REPOSO = [0.0, -100.0, 100.0, 60.0, 0.0, 30.0]       # grados (gripper en %), ejemplo
HIST = 120


class SimBackend:
    modo = "simulado"

    def __init__(self, escala=1.0):
        self.escala = escala
        self.lock = threading.Lock()
        self.fase = "Reposo"; self.fase_i = -1; self.activo = False
        self.q = list(REPOSO); self.qd = list(REPOSO)
        self.err = 0.0; self.vel = 0.0; self.grip_mm = 70.0; self.corr = 20.0
        self.h_err, self.h_vel, self.h_corr = [], [], []
        self.h_q = [[] for _ in JOINTS]
        self.h_q_obj = [[] for _ in JOINTS]
        self.movimiento = self.movimientos = 0
        self.t0 = time.time()
        threading.Thread(target=self._tick, daemon=True).start()

    # ---- telemetría ----
    def _tick(self):
        while True:
            time.sleep(0.1)
            with self.lock:
                t = time.time() - self.t0
                k = 0.25
                for i in range(6):
                    d = self.qd[i] - self.q[i]
                    if abs(d) > 0.4: self.q[i] += k * d      # banda muerta ~0.4° en la simulación
                if self.activo:
                    self.err = max(0.3, 1.4 + 0.9 * math.sin(t * 3) + random.gauss(0, 0.25))
                    self.vel = max(0.0, 0.12 + 0.08 * math.sin(t * 2.1) + random.gauss(0, 0.01)) if self.fase != "Agarre" else 0.0
                else:
                    self.err = max(0.0, random.gauss(0.15, 0.05)); self.vel = 0.0
                self.corr = 62.0 if self.fase == "Agarre" or self.fase in ("Ascenso", "Transporte") else 20.0 + random.gauss(0, 0.8)
                for h, v in ((self.h_err, self.err), (self.h_vel, self.vel * 1000), (self.h_corr, self.corr)):
                    h.append(round(v, 3)); del h[:-HIST]
                for h, v in (*zip(self.h_q, self.q), *zip(self.h_q_obj, self.qd)):
                    h.append(round(v, 1)); del h[:-HIST]

    def telemetria(self):
        with self.lock:
            return dict(fase=self.fase, fase_i=self.fase_i, activo=self.activo, error_mm=round(self.err, 2), vel_mm_s=round(self.vel * 1000),
                        grip_mm=round(self.grip_mm, 1), corriente_mA=round(self.corr),
                        q=[round(x, 1) for x in self.q], q_obj=[round(x, 1) for x in self.qd], juntas=JOINTS,
                        temp=[34 + i + (3 if self.activo else 0) for i in range(6)],
                        h_err=list(self.h_err), h_vel=list(self.h_vel), h_corr=list(self.h_corr),
                        h_q=[list(h) for h in self.h_q], h_q_obj=[list(h) for h in self.h_q_obj],
                        paso_brazo=self.fase_i, unidades=["°"] * 5 + [" %"])

    # ---- interfaz ----
    def reposo(self):
        with self.lock:
            self.qd = list(REPOSO); self.fase = "Reposo"; self.fase_i = -1; self.activo = False; self.grip_mm = 70.0

    def leer_jugada_humana(self, board, pendiente):
        time.sleep(1.0)
        if not pendiente:
            return None, "no marcaste ninguna jugada en el tablero (en simulación se marca con dos clics)"
        return chess.Move.from_uci(pendiente["uci"]), ""

    def _fase(self, nombre, i, dur, obj, grip, esperar):
        with self.lock:
            self.fase, self.fase_i, self.activo = nombre, i, True
            self.qd = [o + random.uniform(-1.5, 1.5) if k < 5 else o for k, o in enumerate(obj)]
        t_fin = time.time() + dur * self.escala
        while time.time() < t_fin:
            esperar(); time.sleep(0.05)
            with self.lock:
                self.grip_mm += 0.2 * (grip - self.grip_mm)
        return

    def ejecutar(self, board, move, pasos, esperar):
        err_a, err_s = [], []
        self.movimientos = len(pasos)
        for self.movimiento, (src, dst, pieza, color) in enumerate(pasos, start=1):
            base = [random.uniform(-30, 30), random.uniform(-80, -40), random.uniform(60, 100), random.uniform(30, 70), 0, 30]
            for nom, dur, i in FASES:
                grip = 70.0 if nom in ("Aproximación", "Hover", "Descenso", "Suelta") else 18.4
                if nom == "Suelta": grip = 70.0
                self._fase(f"{nom}  {src}→{dst}", i, dur, base, grip, esperar)
                with self.lock:
                    if nom == "Agarre": err_a.append(self.err)
                    if nom == "Suelta": err_s.append(self.err)
        self.reposo()
        return dict(ok=True, err_agarre=round(sum(err_a) / len(err_a), 1) if err_a else None, err_soltar=round(sum(err_s) / len(err_s), 1) if err_s else None)
