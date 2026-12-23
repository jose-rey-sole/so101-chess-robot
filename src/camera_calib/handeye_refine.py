#!/usr/bin/env python3
"""Refina la hand-eye (camara->gripper) minimizando DIRECTAMENTE el error de reproyeccion de las esquinas ArUco en todas las poses (6 parametros), usando la FK
medida de cada pose. El giro de esquinas de cada marcador (id) es fisico y constante: se prueban todos los (giro, sentido) por id y se queda el mejor. Sin robot.
  ./py.sh camera_calib/handeye_refine.py"""
import json, sys, itertools
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
import handeye_capture as H
from so101_kin import SO101Kin, load_config
from board_pose import detect_markers
OUT = H.OUT

def lm(fun, x0, iters=40, f_scale=5.0):
    """Levenberg-Marquardt con jacobiano numerico y pesos tipo Cauchy (robusto a esquinas malas). Sin scipy."""
    x = x0.copy(); lam = 1e-2
    def wres(x):
        r = fun(x); w = 1.0 / np.sqrt(1.0 + (r / f_scale) ** 2); return r * w
    r = wres(x); cost = float(r @ r)
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            dx = np.zeros_like(x); dx[k] = 1e-5 if k < 3 else 1e-2; J[:, k] = (wres(x + dx) - r) / dx[k]
        A = J.T @ J; g = J.T @ r; ok = False
        for _ in range(8):
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g); rn = wres(x + step); cn = float(rn @ rn)
            if cn < cost: x, r, cost, lam, ok = x + step, rn, cn, lam * 0.3, True; break
            lam *= 5
        if not ok or np.linalg.norm(step) < 1e-7: break
    return x

def main():
    kin = SO101Kin(cfg=load_config()); geo = H.Geo(kin); K, D, _, _ = H.load_intrinsics("wrist"); caps = [c for c in json.load(open(OUT / "capturas.json")) if c.get("pnp")]
    obs = []                                                                  # (R_g, t_g, id, corners 4x2)
    for c in caps:
        Rg, tg = geo.gripper(np.array(c["q"])); img = cv2.imread(str(OUT / f"wrist_{c['idx']:02d}.jpg"))
        for i, q in detect_markers(img).items():
            if i in (1, 2, 3): obs.append((Rg, tg, i, q))
    ids = sorted({o[2] for o in obs}); print(f"{len(caps)} poses, {len(obs)} observaciones de marcador, ids {ids}")
    Rn, tn = geo.nominal_cam2gripper(); x0 = np.r_[cv2.Rodrigues(Rn)[0].ravel(), tn]
    def resid(x, perm):
        Rx, _ = cv2.Rodrigues(x[:3]); tx = x[3:]; r = []
        for Rg, tg, i, q in obs:
            Rc = Rg @ Rx; tc = Rg @ tx + tg; rv, _ = cv2.Rodrigues(Rc.T); tv = -Rc.T @ tc
            pr, _ = cv2.projectPoints(H.marker_world(i), rv, tv.reshape(3, 1), K, D); sh, rev = perm[i]
            qq = np.roll(q[::-1] if rev else q, sh, 0); r.append((pr.reshape(-1, 2) - qq).ravel())
        return np.concatenate(r)
    best = None
    for combo in itertools.product(itertools.product(range(4), (False, True)), repeat=len(ids)):
        perm = dict(zip(ids, combo))
        xs = lm(lambda x: resid(x, perm), x0); e = float(np.median(np.abs(resid(xs, perm))))
        if best is None or e < best[0]: best = (e, xs, perm)
    e, x, perm = best; Rx, _ = cv2.Rodrigues(x[:3]); tx = x[3:]
    rr = resid(x, perm).reshape(len(obs), 4, 2); per = np.linalg.norm(rr, axis=2).mean(1)
    print(f"mejor asignacion de esquinas {perm}: mediana |error| {e:.2f} px | por observacion: {np.round(per,1)}")
    print("t camara->gripper (mm):", np.round(tx, 1), "| prior:", np.round(tn, 1), "| giro vs prior:", round(float(np.degrees(np.arccos(np.clip((np.trace(Rn.T @ Rx) - 1) / 2, -1, 1)))), 1), "deg")
    # residuo en MUNDO: posicion estimada del centro del marcador (PnP por pose con la X refinada) vs conocida
    errs = []
    for Rg, tg, i, q in obs:
        sh, rev = perm[i]; qq = np.roll(q[::-1] if rev else q, sh, 0); W = H.marker_world(i); W0 = W.copy(); W0[:, 2] = 0
        ok, rv, tv = cv2.solvePnP(W, qq, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE if False else cv2.SOLVEPNP_ITERATIVE, rvec=cv2.Rodrigues((Rg @ Rx).T)[0], tvec=(-(Rg @ Rx).T @ (Rg @ tx + tg)).reshape(3, 1), useExtrinsicGuess=True)
        Rm, _ = cv2.Rodrigues(rv); C = (-Rm.T @ tv).ravel(); Cpred = Rg @ tx + tg; errs.append(float(np.linalg.norm(C - Cpred)))
    print(f"discrepancia de la posicion de la camara (PnP al marcador vs FK+X): media {np.mean(errs):.1f} mm, max {np.max(errs):.1f} mm")
    json.dump(dict(R=Rx.tolist(), t_mm=tx.tolist(), rms_px=e, perm={str(k): list(v) for k, v in perm.items()}, cam_discrepancy_mm=errs), open(OUT / "handeye_refinada.json", "w"), indent=1)
    print("guardado", OUT / "handeye_refinada.json")

if __name__ == "__main__": main()
