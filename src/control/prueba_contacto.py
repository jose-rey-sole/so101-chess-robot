"""PRUEBA DE CONTACTO / WINDUP con el integrador del servo: baja en vertical sobre una ESPONJA, sostiene y retira. Compara I=0 con las ganancias recomendadas. Por defecto SOLO COMPRUEBA.

  ./py.sh control/prueba_contacto.py --alto_esponja_mm 35          # comprobacion y colocacion (sin robot)
  ./py.sh control/prueba_contacto.py --alto_esponja_mm 35 --go     # con la esponja puesta y alguien mirando; parte de park/ready

Secuencia (par limitado a --torque): para I forzado a 0 y luego con las ganancias recomendadas, y para compresiones crecientes (3 y 8 mm): desde 20 mm por encima baja a 4 mm/s, sostiene 4 s, sube.
CORTE inmediato (sube y no pasa a compresiones mayores ni a la fase con I) si: corriente de una junta > --max_mA (confirmada), orden-medida > --max_dev_deg, o temperatura.
Mide: corriente y su crecimiento sosteniendo (windup), avance de las juntas sosteniendo, y al volver arriba el error residual y el sobrepaso. Originales restaurados siempre."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config
from chess_board import Board
import tvlqr as T
from tvlqr_run import approach_path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/precision/contacto"
GAINS = ROOT / "reports/precision/tuning/confirm/ganancias_recomendadas.json"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
REG = dict(P=21, D=22, I=23)
ORIG = dict(P=16, D=32, I=0)
COMPRESIONES_MM = [3.0, 8.0]
ABOVE_MM, V_MM_S, HOLD_S = 20.0, 4.0, 4.0


class Contacted(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alto_esponja_mm", type=float, required=True, help="altura de la esponja sobre el tablero, medida con regla")
    ap.add_argument("--casilla", default="d4"); ap.add_argument("--go", action="store_true"); ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--torque", type=int, default=300); ap.add_argument("--max_mA", type=float, default=300); ap.add_argument("--max_dev_deg", type=float, default=6.0); ap.add_argument("--max_temp", type=int, default=52)
    a = ap.parse_args()
    if not 20 <= a.alto_esponja_mm <= 50: ap.error("la esponja debe medir entre 20 y 50 mm")
    from calibrate_zero_readonly import Contact
    cfg = load_config(); kin = SO101Kin(cfg=cfg); board = Board(cfg, cfg["real_robot"].get("plays", "white")); cp = Contact(kin); dt = T.DT
    gmax = kin.model.joint("gripper").range[1]; top = board.top_z * 1000; low = lambda q: cp(q, gmax * 0.35)[2] - top
    c = board.square_center(a.casilla)[:2]; u_ = c / np.linalg.norm(c); z = np.r_[u_ * np.sin(np.radians(12)), -np.cos(np.radians(12))]; x = np.array([-u_[1], u_[0], 0.0]); x = x if x[0] >= 0 else -x
    zs = np.arange(0.095, 0.028, -0.001); q = kin.q_ref.copy(); Q = []
    for zz in zs:
        q, inf = kin.ik(np.r_[c, zz], z, x, q0=q, max_iters=200, margin=0.02)
        if inf["pos_err_m"] > 0.002: q, inf = kin.ik_multi(np.r_[c, zz], z, x, q0=q, margin=0.02)
        Q.append(q.copy())
    Q = np.array(Q); L = np.array([low(qq) for qq in Q])                      # altura del punto mas bajo del gripper sobre el tablero para cada pose
    def q_low(h):
        if not L.min() <= h <= L.max(): raise SystemExit(f"altura {h:.0f} mm fuera del recorrido ({L.min():.0f}..{L.max():.0f})")
        k = int(np.argmin(np.abs(L - h))); return k
    H = a.alto_esponja_mm; k_hi = q_low(H + ABOVE_MM); k_deep = q_low(H - max(COMPRESIONES_MM))
    if L[k_deep] < 12: raise SystemExit("la compresion maxima dejaria el gripper a menos de 12 mm del tablero")
    q_hi = Q[k_hi]
    print(f"esponja de {H:.0f} mm centrada en {a.casilla}: la pinza baja desde {L[k_hi]:.0f} mm hasta {L[k_deep]:.0f} mm sobre el tablero (TCP {zs[k_hi]*1000:.0f} -> {zs[k_deep]*1000:.0f} mm). Sin esponja nunca baja de {L[k_deep]:.0f} mm.")
    if not a.go: print("COMPROBACION OK (sin tocar el robot). Anade --go con la esponja colocada."); return

    from mirror_raw_readonly import IDS, ARM, CAL, to_model
    from random_squares import Driver, q_to_raw
    cal = json.loads(CAL.read_text()); d = Driver(a.port); ids = {n: IDS[n] for n in ARM}; hold = False; armed = False; rec = json.loads(GAINS.read_text())
    def retry(fn, what):
        for _ in range(5):
            v = fn()
            if v is not None: return v
            time.sleep(0.02)
        raise RuntimeError(f"bus sin respuesta ({what})")
    def set_gains(n, g):
        i = ids[n]
        for k, addr in REG.items():
            for _ in range(5):
                d.w1(i, addr, g[k]); time.sleep(0.03)
                if d.r1(i, addr) == g[k]: break
            else: raise RuntimeError(f"no se pudo escribir {k}={g[k]} en {n}")
    def read():
        r = {n: retry(lambda: d.r2(i, 56), n) for n, i in ids.items()}
        return to_model({**r, "gripper": 3900}, cfg, cal)[:5]
    def send(u):
        r = q_to_raw(u, cfg, cal)
        for n, i in ids.items(): d.goal(i, r[n])
    def currents():
        return np.array([retry(lambda: d.current_mA(i), n) for n, i in ids.items()], float)
    def check_temp():
        for n, i in ids.items():
            v = retry(lambda: d.temp(i), n)
            if v > a.max_temp:
                again = []
                for _ in range(3): time.sleep(0.03); again.append(d.temp(i))
                if all(x is None or x > a.max_temp for x in again): raise RuntimeError(f"temperatura {n} {v} C (confirmada)")
    state = {"u": None}
    def move(tgt, speed=0.45):
        u0 = state["u"]; n = max(1, int(np.ceil(np.max(np.abs(tgt - u0)) / (speed * dt))))
        for k in range(1, n + 1):
            t0 = time.time(); state["u"] = u0 + (tgt - u0) * (k / n); send(state["u"])
            if k % 8 == 0: check_temp()
            time.sleep(max(0.0, dt - (time.time() - t0)))
    def settle_here(sec):
        log = []; t0s = time.time()
        while time.time() - t0s < sec:
            t0 = time.time(); send(state["u"]); log.append((t0 - t0s, state["u"].copy(), read())); time.sleep(max(0.0, dt - (time.time() - t0)))
        return log
    def descend(comp, log):
        """baja de k_hi a la pose con el punto mas bajo en H-comp; registra y corta si hay exceso."""
        k_end = q_low(H - comp); bad = 0; last_k = k_hi
        def tick(phase, t0):
            nonlocal bad
            send(state["u"]); q = read(); mA = currents(); dev = np.degrees(np.abs(state["u"] - q))
            log.append(dict(t=t0, fase=phase, low_cmd=float(L[last_k]), u=np.degrees(state["u"]).round(3).tolist(), q=np.degrees(q).round(3).tolist(), mA=mA.tolist()))
            over = mA.max() > a.max_mA or dev.max() > a.max_dev_deg; bad = bad + 1 if over else 0
            if bad >= 3: raise Contacted(f"corriente {mA.max():.0f} mA, orden-medida {dev.max():.1f} deg ({JOINTS[int(dev.argmax())]}) con la pinza ordenada a {L[last_k]:.0f} mm")
        dur = (L[k_hi] - L[k_end]) / V_MM_S; t0s = time.time()
        while (tt := time.time() - t0s) < dur:
            t0 = time.time(); h = L[k_hi] - V_MM_S * tt; last_k = q_low(max(h, L[k_end])); state["u"] = Q[last_k]; tick("bajar", t0); time.sleep(max(0.0, dt - (time.time() - t0)))
        last_k = k_end; state["u"] = Q[k_end]; t0s = time.time(); n = 0
        while time.time() - t0s < HOLD_S:
            t0 = time.time(); tick("sostener", t0)
            if n % 8 == 0: check_temp()
            n += 1; time.sleep(max(0.0, dt - (time.time() - t0)))
        return k_end
    try:
        for n, i in ids.items():
            if retry(lambda: d.r1(i, 55), "bloqueo") != 1: raise SystemExit(f"{n}: bloqueo distinto de 1: no escribo")
            g = {k: retry(lambda: d.r1(i, addr), k) for k, addr in REG.items()}
            if g != ORIG: raise SystemExit(f"{n} tiene ganancias {g} y no las originales: revisar")
        armed = True
        q_now = read(); park = json.loads((ROOT.parent / "configs/park_pose.json").read_text())["raw"]; q_park = to_model({**park, "gripper": 3900}, cfg, cal)[:5]
        if not any(np.max(np.abs(np.degrees(q_now - qq))[1:4]) < 20 for qq in (q_park, kin.q_ref, q_hi)): raise SystemExit("el brazo no esta cerca de park/ready: ejecuta go_park.py --go")
        path = approach_path(q_now, q_hi, dt)
        if min(low(p) for p in path[::3]) < max(40, H + 8): raise SystemExit("el acercamiento pasaria demasiado cerca de la esponja")
        raw0 = {n: retry(lambda: d.r2(i, 56), n) for n, i in ids.items()}
        for n, i in ids.items(): d.setup(i, 20, 400, 400); d.goal(i, raw0[n])
        for n, i in ids.items(): d.torque_on(i)
        hold = True
        for k, u in enumerate(path):
            t0 = time.time(); send(u)
            if k % 8 == 0: check_temp()
            time.sleep(max(0.0, dt - (time.time() - t0)))
        state["u"] = q_hi.copy(); OUT.mkdir(parents=True, exist_ok=True); stamp = time.strftime("%Y%m%d_%H%M%S"); summary = []
        for fase, gains in (("I=0", {n: {**rec[n], "I": 0} for n in ARM}), ("recomendadas", rec)):
            for n in ARM: set_gains(n, gains[n])
            for i in ids.values(): d.setup(i, 20, 400, a.torque)                  # par limitado durante el contacto
            stop = False
            for comp in COMPRESIONES_MM:
                move(q_hi); before = settle_here(1.5); log = []; cut = None
                try: descend(comp, log)
                except Contacted as ex: cut = str(ex)
                u_from = state["u"].copy(); move(q_hi, 0.25); after = settle_here(2.5)
                s = [r for r in log if r["fase"] == "sostener"]
                eb = np.degrees(np.mean([u - q for _, u, q in before[-15:]], axis=0)); ea = np.degrees(np.mean([u - q for _, u, q in after[-15:]], axis=0))
                qa = np.degrees([q for _, _, q in after]); over = float(np.max(np.abs(qa - qa[-1])[len(qa) // 4:]))
                r = dict(fase=fase, compresion_mm=comp, cortado=cut, mA_max=float(max(max(x["mA"]) for x in log)),
                         mA_crece=(float(np.mean([max(x["mA"]) for x in s[-20:]]) - np.mean([max(x["mA"]) for x in s[:20]])) if len(s) > 40 else None),
                         avance_deg=(np.abs(np.array(s[-1]["q"]) - np.array(s[0]["q"])).round(2).tolist() if s else None),
                         desv_max_deg=float(max(np.max(np.abs(np.array(x["u"]) - np.array(x["q"]))) for x in log)),
                         error_antes=eb.round(2).tolist(), error_despues=ea.round(2).tolist(), movimiento_tardio_deg=round(over, 2), temp=[d.temp(i) for i in ids.values()])
                summary.append(r); (OUT / f"{stamp}_{fase.replace('=', '')}_{int(comp)}mm.json").write_text(json.dumps(log)); (OUT / f"{stamp}_resumen.json").write_text(json.dumps(summary, indent=1))
                print(f"[{fase:12s} {comp:.0f} mm] corriente max {r['mA_max']:.0f} mA, crece sosteniendo {r['mA_crece'] if r['mA_crece'] is None else round(r['mA_crece'])} mA | orden-medida max {r['desv_max_deg']:.1f} deg | avance sosteniendo {max(r['avance_deg']) if r['avance_deg'] else '-'} deg | error al volver cambia {np.max(np.abs(ea-eb)):.2f} deg" + (f" | CORTADO: {cut}" if cut else ""), flush=True)
                if cut: stop = True; break
            for i in ids.values(): d.setup(i, 20, 400, 400)
            move(q_hi)
            for n in ARM: set_gains(n, ORIG)
            if stop: print("corte: no se prueban compresiones mayores ni la siguiente fase"); break
        print("SOSTENIENDO: aparcar con go_park.py --go --release")
    except BaseException as e:
        if hold:
            for n, i in ids.items():
                p = d.r2(i, 56)
                if p is not None:
                    try: d.goal(i, p)                                              # ante un fallo: dejar de empujar (objetivo = posicion actual)
                    except Exception: pass
        print("!!! DETENIDO:", e)
        raise
    finally:
        if armed:
            fail = []
            for n in ARM:
                try: set_gains(n, ORIG)
                except Exception as e: fail.append(f"{n}: {e}")
            print("!!! NO PUDE RESTAURAR: " + "; ".join(fail) + ". Apagar la alimentacion y verificar." if fail else "[ganancias originales restauradas]")
        d.close()


if __name__ == "__main__":
    main()
