#!/usr/bin/env python3
"""Mueve el TCP (pinza CERRADA, sin pieza) a casillas aleatorias del tablero para medir repeticion.

  # 1) SIMULACION / PLAN (por defecto, no toca hardware):
  PYTHONPATH=/dev/shm/so101-phase1-deps:/dev/shm/so101-phase0-deps python control/random_squares.py --n 6 --seed 1 --ref e4
  # 2) REAL (solo con orden explicita del usuario; ver advertencias abajo):
  ... random_squares.py --n 6 --seed 1 --ref e4 --real --speed 0.3

Seguridad del modo real: pide teclear MOVER; exige torque apagado al empezar y brazo cerca de la pose ready;
solo escribe registros SRAM (torque, aceleracion, velocidad, limite de par, posicion objetivo): NO toca EEPROM/firmware;
limita par bajo; cada ciclo comprueba corriente, temperatura y cercania a limites Fusion y, si algo falla, SE QUEDA
SOSTENIDO en la posicion actual (no suelta el brazo) y sale. Los signos/ceros siguen sin validar (fase 3).
"""
import argparse, csv, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config, HERE
from chess_board import Board
from mirror_raw_readonly import Bus, IDS, ARM, CAL, G_REF, to_model
import json

GRIP_LIMIT_RAW = 3900          # limite operativo de cierre (usuario)
GRIP_SPEED, GRIP_ACC, GRIP_TORQUE = 600, 12, 250   # verificados por el usuario
LIMIT_MARGIN_DEG = 2.0         # aborta si una junta (salvo roll) queda a <2 deg de su limite Fusion


# ----------------------------------------------------------------------------- planificacion (solo sim)
def pose_for(kin, xyz, q0, tilt_hint=None):
    q, info, tilt, z_des = kin.ik_auto_tilt(xyz, q0=q0, margin=np.radians(LIMIT_MARGIN_DEG + 0.5))   # la IK respeta el margen a los limites
    return (q, tilt, z_des) if info["ok"] else None


def cart_path(kin, p_a, z_a, q_a, p_b, z_b, step=0.010):
    """Interpola recto en cartesiano a z constante; IK con arranque en caliente. -> lista de q o None."""
    n = max(2, int(np.ceil(np.linalg.norm(p_b - p_a) / step)))
    qs, q = [], q_a
    for s in np.linspace(0, 1, n + 1)[1:]:
        z = (1 - s) * z_a + s * z_b; z /= np.linalg.norm(z)
        q, info = kin.ik(p_a + s * (p_b - p_a), z, q0=q)
        if not info["ok"]:
            return None
        qs.append(q.copy())
    return qs


def plan(kin, board, squares, hover_m, q_start):
    """-> lista de (casilla, [q...]) y casillas descartadas. Cada tramo a altura hover constante."""
    z_h = board.top_z + hover_m
    legs, skipped = [], []
    p_prev, _ = kin.fk(q_start)
    z_prev = np.array([0, 0, -1.0]); q_prev = q_start
    first, cache = True, {}
    for sq in squares:
        c = board.square_center(sq); tgt = np.array([c[0], c[1], z_h])
        pz = pose_for(kin, tgt, q_prev)
        if pz is None:
            skipped.append((sq, "IK no converge")); continue
        qt, tilt, zt = pz
        if first:
            qs = [qt]          # primer tramo: interpolacion articular desde la pose ready (se valida abajo)
        else:
            qs = cart_path(kin, p_prev, z_prev, q_prev, tgt, zt)
            if qs is None:
                skipped.append((sq, "trayecto recto inalcanzable")); continue
        bad = [n for q in qs for n, v, l, h in zip(ARM, q, kin.lo, kin.hi)
               if n != "wrist_roll" and not (l + np.radians(LIMIT_MARGIN_DEG) <= v <= h - np.radians(LIMIT_MARGIN_DEG))]
        if bad:
            skipped.append((sq, f"cerca de limite Fusion: {sorted(set(bad))}")); continue
        if sq in cache:                      # revisita: terminar EXACTAMENTE en la misma pose articular (repeticion)
            if np.max(np.abs(cache[sq] - qs[-1])[:4]) > np.radians(3):
                skipped.append((sq, "la pose repetida difiere >3 deg en juntas 1-4")); continue
            qs = qs + [cache[sq].copy()]
        else:
            cache[sq] = qs[-1].copy()
        legs.append((sq, qs, tilt))
        p_prev, z_prev, q_prev, first = tgt, zt, qs[-1], False
    return legs, skipped


# ----------------------------------------------------------------------------- conversion q -> raw
def q_to_raw(q6_arm, cfg, cal):
    """Inversa EXACTA de mirror_raw_readonly.to_model para las 5 juntas del brazo."""
    jm, out = cfg["real_robot"]["joint_map"], {}
    for n, v in zip(ARM, q6_arm):
        deg = np.degrees((v - jm[n]["offset_rad"]) / jm[n]["sign"])
        if n == "wrist_roll":
            out[n] = int(round(2048 + deg * 4096 / 360)) % 4096
        else:
            raw = int(round(2048 + deg * 4096 / 360))        # misma conversion que mirror_raw_readonly.to_model
            if cal[n]["range_min"] - 4 <= raw < cal[n]["range_min"] or cal[n]["range_max"] < raw <= cal[n]["range_max"] + 4:
                raw = min(max(raw, cal[n]["range_min"]), cal[n]["range_max"])      # ruido del encoder (<=4 cuentas) junto al tope (pose park): se ORDENA el limite, nunca fuera de el
            if not (cal[n]["range_min"] <= raw <= cal[n]["range_max"]):
                raise ValueError(f"{n}: raw {raw} fuera del rango calibrado {cal[n]['range_min']}..{cal[n]['range_max']}")
            out[n] = raw
    return out


# ----------------------------------------------------------------------------- hardware (solo --real)
class Driver(Bus):
    def _w(self, fn, i, a, v):
        """Escritura con hasta 5 reintentos (sin respuesta/paquete corrupto del bus). Solo falla si TODOS fallan."""
        for k in range(5):
            r = fn(self.ph, i, a, int(v))
            if r[-2] == 0 and r[-1] == 0: return
            time.sleep(0.01 * (k + 1))
        raise RuntimeError(f"fallo de escritura ID{i} addr{a} tras 5 intentos: {r}")
    def w1(self, i, a, v): self._w(self.pk.write1ByteTxRx, i, a, v)
    def w2(self, i, a, v): self._w(self.pk.write2ByteTxRx, i, a, v)
    def setup(self, i, acc, speed, tq):      # SRAM: 41 aceleracion, 46 velocidad, 48 limite de par
        self.w1(i, 41, acc); self.w2(i, 46, speed); self.w2(i, 48, tq)
    def goal(self, i, raw): self.w2(i, 42, raw)
    def torque_on(self, i): self.w1(i, 40, 1)
    def torque_off(self, i): self.w1(i, 40, 0)
    def current_mA(self, i): v = self.r2(i, 69); return None if v is None else v * 6.5
    def temp(self, i): return self.r1(i, 63)


def make_viewer(cfg, kin):
    """Ventana MuJoCo pasiva en ESTE proceso: lee raw (ya leidos por el bucle) y mueve el gemelo. Si se cierra, el robot sigue."""
    import mujoco, mujoco.viewer as mjv
    m = mujoco.MjModel.from_xml_path(str(HERE / cfg["model"]["scene_xml"])); dd = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, dd, m.key("ready").id)
    adr = {n: m.jnt_qposadr[m.joint(n).id] for n in ARM + ["gripper", "jaw_1_slide", "jaw_2_slide"]}
    gmax = m.jnt_range[m.joint("gripper").id, 1]
    v = mjv.launch_passive(m, dd)
    calj = json.loads(CAL.read_text())
    def update(raw):
        if raw is None or any(x is None for x in raw.values()) or not v.is_running(): return
        q = to_model(raw, cfg, calj)
        for k, n in enumerate(ARM):
            dd.qpos[adr[n]] = (q[k] + np.pi) % (2 * np.pi) - np.pi if n == "wrist_roll" else q[k]
        g = float(np.clip(q[5], 0, gmax)); dd.qpos[adr["gripper"]] = g
        dd.qpos[adr["jaw_1_slide"]] = dd.qpos[adr["jaw_2_slide"]] = 0.04 + 0.0072 * (g - gmax)
        mujoco.mj_forward(m, dd); v.sync()
    return update


def run_real(cfg, kin, legs, a, cal):
    ids = IDS
    d = Driver(a.port or cfg["real_robot"]["port"])
    hold = False
    try:
        for n, i in ids.items():
            if n != "gripper" and d.torque(i) != 0:       # el gripper puede venir cerrado y sostenido (gripper_cycle.py)
                raise SystemExit(f"{n}: torque activo al empezar. Apaga el torque y reintenta.")
        view = make_viewer(cfg, kin) if a.viewer else (lambda raw: None)
        raw0 = d.raw(); q0 = to_model(raw0, cfg, cal)
        view(raw0)
        q0a = q0[:5].copy(); q0a[4] = (q0a[4] + np.pi) % (2 * np.pi) - np.pi
        dev = np.degrees(np.abs(q0a[:4] - kin.q_ref[:4]))
        if np.any(dev > 15):
            raise SystemExit(f"El brazo no esta cerca de la pose ready (desviacion deg {np.round(dev,1)}). Llevalo a mano a ready.")
        print("\nSe va a: activar torque (par limitado), CERRAR el gripper a raw", GRIP_LIMIT_RAW,
              "y mover el brazo por", len(legs), "casillas a --speed", a.speed)
        if input("Escribe MOVER para continuar (cualquier otra cosa cancela): ").strip() != "MOVER":
            raise SystemExit("cancelado")
        # 1) objetivos = posicion actual ANTES de activar torque (sin salto)
        for n, i in ids.items():
            d.setup(i, GRIP_ACC if n == "gripper" else a.acc, GRIP_SPEED if n == "gripper" else a.servo_speed,
                    GRIP_TORQUE if n == "gripper" else a.torque)
            d.goal(i, raw0[n])
        tq_ = {n: d.torque(i) for n, i in ids.items()}
        print("torque ANTES de activarlo (diagnostico):", tq_)
        if any(v for n, v in tq_.items() if n != "gripper"):
            print("AVISO: algun servo ya tiene torque tras escribir la configuracion SRAM (comportamiento inesperado).")
        for n, i in ids.items():
            d.torque_on(i)
        hold = True                       # a partir de aqui, ante fallo: sostener posicion
        # 2) cerrar gripper hasta el limite operativo (parando si deja de avanzar = contacto)
        d.goal(ids["gripper"], GRIP_LIMIT_RAW)
        t_end = time.time() + 8
        while time.time() < t_end:
            g = d.r2(ids["gripper"], 56)
            if g is not None and g >= GRIP_LIMIT_RAW - 15: break
            view(d.raw()); time.sleep(0.05)
        print("gripper cerrado, raw", d.r2(ids["gripper"], 56))

        log = open(a.csv, "w", newline=""); w = csv.writer(log)
        w.writerow(["visita", "casilla", "t"] + [f"goal_{n}" for n in ARM] + [f"raw_{n}" for n in ARM] +
                   [f"err_{n}" for n in ARM] + ["max_mA"])
        dt, vmax = 1.0 / a.hz, a.speed * cfg["real_robot"]["max_joint_speed_rad_s"]
        q_cur = q0a.copy(); max_mA = 0.0
        roll_fixed = int(raw0["wrist_roll"])          # el roll NO se mueve: su cero esta pegado a la costura 4095->0 (vuelta larga)
        def tr(q):
            r = q_to_raw(q, cfg, cal); r["wrist_roll"] = roll_fixed; return r
        def confirm(read, limit, i):
            """Una lectura sobre el limite solo cuenta si se CONFIRMA en 3 relecturas seguidas (paquetes corruptos del bus)."""
            v = read(i)
            if v is None or v <= limit: return v
            for _ in range(3):
                time.sleep(0.02); w2_ = read(i)
                if w2_ is None or w2_ <= limit: return w2_ if w2_ is not None else v * 0
            return v
        def guard():
            nonlocal max_mA
            for n, i in ids.items():
                if n != "gripper":
                    c = confirm(d.current_mA, a.max_current_mA, i)
                    if c is not None:
                        max_mA = max(max_mA, c)
                        if c > a.max_current_mA: raise RuntimeError(f"sobrecorriente {n}: {c:.0f} mA (confirmada)")
                t = confirm(d.temp, a.max_temp, i)
                if t is not None and t > a.max_temp: raise RuntimeError(f"temperatura {n}: {t} C (confirmada)")
                if n == "gripper":
                    g = d.r2(i, 56)
                    if g is not None and g > GRIP_LIMIT_RAW + 60: raise RuntimeError(f"gripper paso del limite: raw {g}")
        def go(q_to, label, k, log_arrival=False):
            nonlocal q_cur, max_mA
            dist = np.max(np.abs(q_to - q_cur)); n_steps = max(1, int(np.ceil(dist / (vmax * dt))))
            for s in range(1, n_steps + 1):
                q = q_cur + (q_to - q_cur) * s / n_steps
                raws = tr(q)
                for n in ARM: d.goal(ids[n], raws[n])
                guard()
                if s % 4 == 0: view(d.raw())              # MuJoCo muestra los ENCODERS reales (no el objetivo)
                time.sleep(dt)
            q_cur = q_to.copy()
            if log_arrival:
                time.sleep(0.4); view(d.raw())
                rr = {n: np.mean([d.r2(ids[n], 56) for _ in range(10)]) for n in ARM}
                tg = tr(q_to)
                w.writerow([k, label, round(time.time(), 2)] + [tg[n] for n in ARM] + [round(rr[n], 1) for n in ARM] +
                           [round(rr[n] - tg[n], 1) for n in ARM] + [round(max_mA)])
                log.flush(); print(f"  visita {k:2d} {label}: err raw", {n: round(rr[n]-tg[n],1) for n in ARM})
        k = 0
        for sq, qs, tilt in legs:
            print(f"-> {sq} (inclinacion {tilt:.0f} deg)")
            for q in qs: go(q, sq, k)
            k += 1; go(qs[-1], sq, k, log_arrival=True)
        print("Volviendo a ready...")
        go(kin.q_ref.copy(), "ready", k + 1, log_arrival=True)
        print(f"Fin. Corriente max brazo {max_mA:.0f} mA. Log: {a.csv}")
        input("SOSTEN el brazo y pulsa ENTER para APAGAR el torque (si no, queda sostenido): ")
        for n, i in ids.items(): d.torque_off(i)
        hold = False
    except BaseException as e:
        if hold:                                    # objetivo = posicion actual (si no, el servo seguiria hacia el ultimo objetivo)
            for n, i in ids.items():
                for _ in range(3):
                    p = d.r2(i, 56)
                    if p is not None:
                        try: d.goal(i, p)
                        except Exception: pass
                        break
        print("\n!!! DETENIDO:", e, "-> objetivo = posicion actual en todos los servos; SOSTENIDO (torque ON)." if hold else "")
        raise
    finally:
        d.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="numero de casillas aleatorias")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", default=None, help="casilla de referencia a la que se vuelve entre casillas (repeticion)")
    ap.add_argument("--hover_mm", type=float, default=60.0, help="altura del centro de pads sobre el tablero")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--viewer", action="store_true", help="ventana MuJoCo con los encoders reales durante el movimiento")
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--hz", type=float, default=30)
    ap.add_argument("--torque", type=int, default=400, help="limite de par SRAM del brazo (0-1000)")
    ap.add_argument("--acc", type=int, default=20)
    ap.add_argument("--servo_speed", type=int, default=400, help="velocidad objetivo del servo (cuentas/s)")
    ap.add_argument("--max_current_mA", type=float, default=600)
    ap.add_argument("--max_temp", type=int, default=55)
    ap.add_argument("--port", default=None)
    ap.add_argument("--csv", default=str(HERE / "reports/phase2/random_squares_real.csv"))
    a = ap.parse_args()
    cfg = load_config(); board = Board(cfg, cfg["real_robot"].get("plays", "white")); kin = SO101Kin(cfg=cfg)
    cal = json.loads(CAL.read_text())

    rng = np.random.default_rng(a.seed)
    allsq = [f + str(r) for f in "abcdefgh" for r in range(1, 9)]
    cand = [str(x) for x in rng.permutation(allsq)]
    if a.ref:
        ok_ref, why = plan(kin, board, [a.ref], a.hover_mm / 1000, kin.q_ref.copy())
        if not ok_ref:
            raise SystemExit(f"La casilla de referencia {a.ref} NO es alcanzable: {why}. Elige otra (p. ej. e6).")
    seq = []
    for sq in cand:
        if sq == a.ref: continue
        seq.append(sq)
        if a.ref: seq.append(a.ref)
    # se planifican suficientes candidatas y se recorta a n casillas aleatorias validas
    legs_all, skipped = plan(kin, board, seq[: 4 * a.n * (2 if a.ref else 1)], a.hover_mm / 1000, kin.q_ref.copy())
    legs, rnd_count = [], 0
    for L in legs_all:
        if legs and legs[-1][0] == L[0]: continue      # sin visitas consecutivas a la misma casilla
        legs.append(L)
        if L[0] != a.ref: rnd_count += 1
        if rnd_count >= a.n and (not a.ref or L[0] == a.ref): break
    print(f"Plan (seed {a.seed}, hover {a.hover_mm} mm, gripper CERRADO): {[L[0] for L in legs]}")
    for sq, qs, tilt in legs:
        print(f"  {sq}: inclinacion {tilt:4.0f} deg | q(deg) {np.round(np.degrees(qs[-1]), 1)}")
    for sq, why in skipped[:10]:
        print(f"  descartada {sq}: {why}")
    # verificacion de la conversion q->raw->q (consistencia con el espejo)
    err = 0.0
    for sq, qs, tilt in legs:
        r = q_to_raw(qs[-1], cfg, cal); r["gripper"] = int(G_REF)
        q_b = to_model(r, cfg, cal)[:5]; d = (q_b - qs[-1] + np.pi) % (2*np.pi) - np.pi
        err = max(err, float(np.max(np.abs(np.degrees(d)))))
    print(f"Ida y vuelta q->raw->q: error max {err:.3f} deg (cuantizacion del encoder ~0.09 deg)")
    if not a.real:
        print("SIMULACION: sin hardware. Para el robot real anade --real (con tu confirmacion)."); return
    run_real(cfg, kin, legs, a, cal)


if __name__ == "__main__":
    main()
