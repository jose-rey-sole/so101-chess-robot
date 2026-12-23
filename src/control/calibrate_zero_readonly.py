#!/usr/bin/env python3
"""FASE 3 (SOLO LECTURA, torque apagado): calibra los ceros de las juntas 1-4 usando el TABLERO como patron.

Metodo: con el gripper CERRADO, apoyas a mano el BORDE MAS BAJO de los pads en el CENTRO de una casilla (z = cara del tablero).
El script lee los raw, calcula con el modelo (mallas del gripper) donde queda el punto mas bajo del gripper y lo compara con
el centro de la casilla. Ese error (mm) se registra y se PROPONE una correccion de offsets (no se escribe nada: ni robot ni config).
Asume que base y tablero estan donde dice Fusion (montaje identico al MuJoCo).

  export PYTHONPATH=/dev/shm/so101-phase1-deps:/dev/shm/so101-phase0-deps
  python control/calibrate_zero_readonly.py --list                     # casillas alcanzables y guia de pose
  python control/calibrate_zero_readonly.py --squares a6,h6,d7,f8      # interactivo (robot con torque apagado)
  python control/calibrate_zero_readonly.py --from_csv reports/phase3/lecturas.csv
  python control/calibrate_zero_readonly.py --selftest                 # prueba del solver sin robot
Solo las juntas 1-4 (pan, lift, elbow, wrist_flex). El wrist_roll y el gripper NO se calibran aqui.
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kin, load_config, HERE
from chess_board import Board
from mirror_raw_readonly import Bus, IDS, ARM, CAL, to_model

OUT = HERE / "reports/phase3"
FREE = [0, 1, 2, 3]
G_CLOSED = 0.027          # rad: cierre operativo (raw 3900)
R = 0.0072


class Contact:
    """Punto mas bajo (mm, mundo) de las mallas del gripper para una q dada, con el gripper cerrado."""
    def __init__(self, kin):
        self.k, m = kin, kin.model
        self.d = mujoco.MjData(m)
        b0 = m.jnt_bodyid[m.joint("wrist_roll").id]
        def desc(x):
            while x > 0:
                if x == b0: return True
                x = m.body_parentid[x]
            return False
        self.g = [i for i in range(m.ngeom) if desc(m.geom_bodyid[i]) and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
        self.V = {i: m.mesh_vert[m.mesh_vertadr[m.geom_dataid[i]]: m.mesh_vertadr[m.geom_dataid[i]] + m.mesh_vertnum[m.geom_dataid[i]]] for i in self.g}
        self.adr = {n: m.jnt_qposadr[m.joint(n).id] for n in ("gripper", "jaw_1_slide", "jaw_2_slide")}
        self.gmax = m.jnt_range[m.joint("gripper").id, 1]

    def __call__(self, q5, g=G_CLOSED):
        d = self.d
        d.qpos[self.k.qadr] = q5
        d.qpos[self.adr["gripper"]] = g
        d.qpos[self.adr["jaw_1_slide"]] = d.qpos[self.adr["jaw_2_slide"]] = 0.04 + R * (g - self.gmax)
        mujoco.mj_kinematics(self.k.model, d)
        best = None
        for i in self.g:
            W = self.V[i] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
            j = int(np.argmin(W[:, 2]))
            if best is None or W[j, 2] < best[2]: best = W[j]
        return best * 1000


def target_pose(kin, cp, board, sq, q0=None, iters=8):
    """Pose del modelo con el punto mas bajo en el centro de la casilla (guia + comprobacion). -> (q, tilt, ok)."""
    c = board.square_center(sq); tgt = np.array([c[0], c[1], board.top_z])
    p = tgt + np.array([0, 0, 0.015]); q = q0
    for _ in range(iters):
        q, info, tilt, _ = kin.ik_auto_tilt(p, q0=q)
        if not info["ok"]: return None, None, False
        e = tgt - cp(q) / 1000
        if np.linalg.norm(e) < 2e-4: break
        p = p + e
    ok = np.linalg.norm(tgt - cp(q) / 1000) < 1e-3 and np.all(q > kin.lo + np.radians(3)) and np.all(q < kin.hi - np.radians(3))
    return q, tilt, bool(ok)


def solve(res_fn, n=len(FREE), iters=15, lam=1e-3):
    d = np.zeros(n)
    for _ in range(iters):
        r0 = res_fn(d); J = np.zeros((len(r0), n))
        for k in range(n):
            e = np.zeros(n); e[k] = 1e-5; J[:, k] = (res_fn(d + e) - r0) / 1e-5
        step = np.linalg.solve(J.T @ J + lam * np.eye(n), -J.T @ r0); d += step
        if np.max(np.abs(step)) < 1e-9: break
    sv = np.linalg.svd(J, compute_uv=False)
    return d, res_fn(d).reshape(-1, 3), sv[0] / max(sv[-1], 1e-12)


def report(cp, cfg, rows):
    jm = cfg["real_robot"]["joint_map"]
    def res(d):
        r = []
        for x in rows:
            q = np.array(x["q"], float).copy(); q[FREE] += d
            r.append(cp(q, x["g"]) - x["target"])
        return np.concatenate(r)
    e0 = res(np.zeros(len(FREE))).reshape(-1, 3)
    print("\n=== ANTES: punto mas bajo del gripper (modelo con encoders) - centro de casilla, mm ===")
    for x, e in zip(rows, e0):
        print(f"  {x['sq']}: error {np.round(e,1)}  |e|={np.linalg.norm(e):.1f} mm")
    print(f"  RMS = {np.sqrt(np.mean(np.sum(e0**2,1))):.2f} mm")
    out = dict(e0=e0)
    if len(rows) >= 3:
        d, r, cond = solve(res)
        print("\n=== PROPUESTA (NO aplicada) ===")
        for k, j in enumerate(FREE):
            n = ARM[j]; print(f"  {n:14s} delta {np.degrees(d[k]):+6.2f} deg -> offset_rad {jm[n]['offset_rad']:+.4f} -> {jm[n]['offset_rad']+d[k]:+.4f}")
        rms = np.sqrt(np.mean(np.sum(r**2, 1)))
        print(f"  residuo RMS = {rms:.2f} mm | condicion = {cond:.0f}")
        if cond > 200: print("  AVISO: mal condicionado: usa casillas mas distintas (izq/der, cerca/lejos).")
        if np.max(np.abs(np.degrees(d))) > 5: print("  AVISO: delta > 5 deg: sospecha de SIGNO invertido, casilla equivocada o tablero/base desplazados.")
        if rms > 3: print("  AVISO: residuo > 3 mm: los ceros no bastan; revisa signos, posicion de base/tablero o el apoyo del pad.")
        out.update(delta=d, rms=rms, cond=cond)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--squares", default="a2,h2,d6,e1")
    ap.add_argument("--port", default=None)
    ap.add_argument("--from_csv", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); kin = SO101Kin(cfg=cfg); board = Board(cfg, cfg["real_robot"].get("plays", "white")); cp = Contact(kin)
    tgt = lambda sq: np.array([*(board.square_center(sq)[:2] * 1000), board.top_z * 1000])

    if a.list or a.selftest:
        q = kin.q_ref.copy(); ok_sq = {}
        for f in "abcdefgh":
            for r in range(1, 9):
                sq = f"{f}{r}"; qq, tilt, ok = target_pose(kin, cp, board, sq, q0=q)
                if ok: ok_sq[sq] = (qq, tilt)
        if a.list:
            print("Casillas alcanzables (pose guia; el gripper apunta hacia abajo inclinado hacia fuera 'tilt'):")
            for sq, (qq, t) in ok_sq.items(): print(f"  {sq}: tilt {t:3.0f} deg | q guia (pan,lift,elbow,wflex) {np.round(np.degrees(qq[:4]),0)}")
            return
        e = np.radians([1.5, -2.0, 1.0, 2.5]); sel = [s for s in a.squares.split(",") if s in ok_sq]
        rows = [dict(sq=s, q=ok_sq[s][0] + np.r_[e, 0], g=G_CLOSED, target=tgt(s)) for s in sel]
        o = report(cp, cfg, rows)
        print("\nSELFTEST: delta", np.round(np.degrees(o["delta"]), 3), "esperado", np.round(-np.degrees(e), 3),
              "->", "OK" if np.max(np.abs(o["delta"] + e)) < 1e-3 else "FALLO")
        return

    cal = json.loads(CAL.read_text()); rows = []; OUT.mkdir(parents=True, exist_ok=True)
    if a.from_csv:
        for r in csv.DictReader(open(a.from_csv)):
            raw = {n: float(r[f"raw_{n}"]) for n in IDS}; q6 = to_model(raw, cfg, cal)
            rows.append(dict(sq=r["sq"], q=q6[:5], g=float(np.clip(q6[5], 0, cp.gmax)), target=tgt(r["sq"])))
    else:
        bus = Bus(a.port or cfg["real_robot"]["port"]); qg = None
        try:
            for n, i in IDS.items():
                if bus.torque(i) != 0: raise SystemExit(f"{n}: torque activo. Esta fase exige torque apagado.")
            lec = open(OUT / "lecturas.csv", "w", newline=""); w = csv.writer(lec)
            w.writerow(["sq"] + [f"raw_{n}" for n in IDS])
            for sq in a.squares.split(","):
                qq, tilt, ok = target_pose(kin, cp, board, sq, q0=qg)
                if not ok: print(f"{sq}: NO alcanzable en el modelo; omito."); continue
                qg = qq
                print(f"\n=== CASILLA {sq} ===  guia: pan {np.degrees(qq[0]):.0f}, lift {np.degrees(qq[1]):.0f}, elbow {np.degrees(qq[2]):.0f}, "
                      f"wrist_flex {np.degrees(qq[3]):.0f} deg; pinza inclinada {tilt:.0f} deg hacia fuera")
                input("  Apoya el BORDE MAS BAJO de los pads (gripper cerrado) en el CENTRO de la casilla y deja el brazo quieto. ENTER... ")
                buf = []
                for _ in range(40):
                    r = bus.raw()
                    if all(v is not None for v in r.values()): buf.append([r[k] for k in IDS])
                    time.sleep(0.02)
                A = np.array(buf, float); m = dict(zip(IDS, A.mean(0))); s = A.std(0)[:5].max()
                if s > 2: print(f"  AVISO: el brazo se movio ({s:.1f} cuentas). Repite esta casilla.")
                q6 = to_model(m, cfg, cal)
                w.writerow([sq] + [round(m[n], 1) for n in IDS]); lec.flush()
                rows.append(dict(sq=sq, q=q6[:5], g=float(np.clip(q6[5], 0, cp.gmax)), target=tgt(sq)))
                e = cp(q6[:5], rows[-1]["g"]) - tgt(sq)
                print(f"  error provisional (modelo - casilla): {np.round(e,1)} mm")
        finally:
            bus.close()

    o = report(cp, cfg, rows)
    with open(OUT / "errores_tcp.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["casilla", "err_x_mm", "err_y_mm", "err_z_mm", "err_norm_mm"])
        for x, e in zip(rows, o["e0"]): w.writerow([x["sq"], *np.round(e, 2), round(float(np.linalg.norm(e)), 2)])
    print(f"\nGuardado: {OUT/'errores_tcp.csv'}   (config.yaml NO modificado)")


if __name__ == "__main__":
    main()
