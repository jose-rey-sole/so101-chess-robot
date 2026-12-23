#!/usr/bin/env python3
"""Calibracion cinematica con las fotos de muneca. NO toca el robot.
  PYTHONDONTWRITEBYTECODE=1 <venv del juego>/python src/calibrado/calibrar.py [carpeta_sesion]

Incognitas: ceros de hombro/codo/muneca (y, segun el modelo, montaje de cada eslabon, flexion...), montaje de la camara y pose de la hoja.
Pan y giro de muneca no son observables aparte (se confunden con la pose de la hoja y de la camara): quedan en cero."""
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

import comun as C
import ver_hoja as V

m, d = C.kin.model, C.kin.data
B_ANTEBRAZO, B_MUNECA = m.body("lower_arm").id, m.body("wrist").id
POS0 = m.body_pos.copy()
TCP_G = m.site("tcp").pos.copy() * 1000
Tgc0, Tbs0 = C.inicial()
_opt = np.load(C.AQUI / "intrinsecos_sesion.npz")
C.K, C.D = _opt["K"], _opt["D"]
V.K, V.D = _opt["K"], _opt["D"]
PLANTILLA = cv2.imread(str(C.AQUI / "hoja_254ppp.png"), 0)

# d: cero de junta (deg) | r/t: giro (deg) y desplazamiento (mm) del montaje de cada eslabon | c: flexion (deg/Nm)
# h: holgura de pan y giro (deg; las otras juntas se aproximan siempre por el mismo lado) | k: escala de encoder (%)
CEROS = ["d1", "d2", "d3"]
GEOM = CEROS + [f"{c}{n}{a}" for n in "2345" for c in "rt" for a in "xyz"]
FLEX = ["c1", "c2", "c3"]
MODELOS = {"CAD sin tocar": [],
           "ceros de las juntas": CEROS,
           "geometria completa": GEOM,
           "geometria + flexion": GEOM + FLEX,
           "geometria + flexion + holgura": GEOM + FLEX + ["h0", "h4"],
           "geometria + flexion + escala": GEOM + FLEX + [f"k{j}" for j in range(5)]}
PRIOR = dict(d1=6.0, d2=6.0, d3=6.0, c1=1.5, c2=1.5, c3=1.5, h0=0.8, h4=0.8, **{f"k{j}": 1.0 for j in range(5)},
             **{f"r{n}{a}": 2.0 for n in "2345" for a in "xyz"}, **{f"t{n}{a}": 3.0 for n in "2345" for a in "xyz"})
QUAT0 = m.body_quat.copy()
ESLABON = {n: m.body(b).id for n, b in (("2", "upper_arm"), ("3", "lower_arm"), ("4", "wrist"), ("5", "gripper"))}


def rodr(v):
    return cv2.Rodrigues(np.asarray(v, float))[0]


def parametros(x, extra):
    Tgc = C.T(rodr(x[0:3]) @ Tgc0[:3, :3], Tgc0[:3, 3] + x[3:6])
    Tbs = C.T(rodr(x[6:9]) @ Tbs0[:3, :3], Tbs0[:3, 3] + x[9:12])
    return Tgc, Tbs, dict(zip(extra, x[12:]))


def gripper(q, e, sentido=None):
    """Pose del gripper con las correcciones. q: encoders convertidos al modelo (rad)."""
    q = q.copy()
    m.body_pos[:] = POS0; m.body_quat[:] = QUAT0
    for n, b in ESLABON.items():
        if f"t{n}x" in e:
            m.body_pos[b] = POS0[b] + np.array([e[f"t{n}x"], e[f"t{n}y"], e[f"t{n}z"]]) / 1000
            giro = np.radians([e[f"r{n}x"], e[f"r{n}y"], e[f"r{n}z"]])
            ang = np.linalg.norm(giro)
            if ang > 0:
                dq, out = np.zeros(4), np.zeros(4)
                mujoco.mju_axisAngle2Quat(dq, giro / ang, ang); mujoco.mju_mulQuat(out, QUAT0[b], dq)
                m.body_quat[b] = out
    q0 = q.copy()
    if "c1" in e:
        d.qpos[C.kin.qadr] = q; d.qvel[:] = 0; mujoco.mj_forward(m, d)
        tau = d.qfrc_bias[C.kin.dadr].copy()
        for j, k in ((1, "c1"), (2, "c2"), (3, "c3")):
            q[j] += np.radians(e[k]) * tau[j]
    for j, k in ((1, "d1"), (2, "d2"), (3, "d3")):
        q[j] += np.radians(e.get(k, 0.0))
    for j in (0, 4):
        if f"h{j}" in e and sentido is not None:
            q[j] -= np.radians(e[f"h{j}"]) * sentido[j] / 2
    if "k0" in e:
        q += np.array([e[f"k{j}"] for j in range(5)]) / 100 * q0
    return C.gripper(q)


def residuo(x, extra, obs):
    Tgc, Tbs, e = parametros(x, extra)
    out = []
    for o in obs:
        px, _ = C.proyectar(o["obj"], gripper(o["q"], e, o.get("sentido")), Tgc, Tbs)
        out.append((px - o["px"]).ravel())
    prior = [x[12 + i] / PRIOR[k] for i, k in enumerate(extra)]
    prior += list(x[0:3] / np.radians(6)) + list(x[3:6] / 12.0)            # la camara no puede haberse movido mucho
    return np.concatenate(out), np.array(prior)


def ajustar(extra, obs, x0=None, vueltas=40):
    """Levenberg-Marquardt con perdida robusta (Huber, 2 px)."""
    x = np.zeros(12 + len(extra)) if x0 is None else x0.copy()
    paso = np.r_[np.full(3, 1e-3), np.full(3, 0.1), np.full(3, 1e-3), np.full(3, 0.1), np.full(len(extra), 0.05)]
    lam = 1e-2

    def total(x_):
        r, p = residuo(x_, extra, obs)
        w = np.sqrt(np.minimum(1.0, 2.0 / np.maximum(np.abs(r), 1e-9)))
        return r, p, w

    r, p, w = total(x)
    costo = np.sum((w * r) ** 2) + np.sum(p ** 2) * 4
    for _ in range(vueltas):
        J = np.empty((len(r) + len(p), len(x)))
        for k in range(len(x)):
            dx = np.zeros_like(x); dx[k] = paso[k]
            r1, p1 = residuo(x + dx, extra, obs)
            J[:, k] = np.r_[w * (r1 - r), (p1 - p) * 2] / paso[k]
        b = np.r_[w * r, p * 2]
        A, g = J.T @ J, J.T @ b
        mejorado = False
        for _ in range(8):
            xn = x - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-6), g)
            rn, pn, wn = total(xn)
            cn = np.sum((wn * rn) ** 2) + np.sum(pn ** 2) * 4
            if cn < costo:
                mejorado = (costo - cn) / costo
                x, r, p, w, costo, lam = xn, rn, pn, wn, cn, lam / 3
                break
            lam *= 8
        if mejorado is False or mejorado < 1e-6:
            break
    return x


def error_pose(x, extra, o):
    """-> (reproyeccion en mm sobre la hoja por punto, distancia en mm entre la punta segun la camara y segun la FK)"""
    Tgc, Tbs, e = parametros(x, extra)
    Tbg = gripper(o["q"], e, o.get("sentido"))
    px, z = C.proyectar(o["obj"], Tbg, Tgc, Tbs)
    mm = np.linalg.norm(px - o["px"], axis=1) * z / C.K[0, 0]
    tip = np.nan
    if len(o["obj"]) >= 8:
        Tcs = np.linalg.inv(Tbg @ Tgc) @ Tbs
        _, rv, tv = cv2.solvePnP(o["obj"], o["px"], C.K, C.D, cv2.Rodrigues(Tcs[:3, :3])[0], Tcs[:3, 3].reshape(3, 1).copy(), True, cv2.SOLVEPNP_ITERATIVE)
        Tbg_cam = Tbs @ np.linalg.inv(C.T(rodr(rv), tv)) @ np.linalg.inv(Tgc)
        tip = float(np.linalg.norm((Tbg_cam @ np.r_[TCP_G, 1])[:3] - (Tbg @ np.r_[TCP_G, 1])[:3]))
    return mm, tip


def marcas_de(gris):
    p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    c, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p).detectMarkers(gris)
    if ids is None:
        return np.empty((0, 3)), np.empty((0, 2))
    ok = [(int(i), k.reshape(4, 2)) for i, k in zip(ids.ravel(), c) if int(i) in C.MARCAS]
    if not ok:
        return np.empty((0, 3)), np.empty((0, 2))
    return np.vstack([C.MARCAS[i] for i, _ in ok]), np.vstack([k for _, k in ok])


def main():
    ses = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(C.AQUI.glob("sesion_*"))[-1]
    capturas = json.loads((ses / "capturas.json").read_text())
    fotos = []
    for c in capturas:
        gris = cv2.cvtColor(cv2.imread(str(ses / f"pose_{c['k']:02d}.jpg")), cv2.COLOR_BGR2GRAY)
        obj, px = marcas_de(gris)
        previo = np.array(capturas[len(fotos) - 1]["q_raw"] if fotos else [2058, 1876, 1979, 3082, 2061])
        fotos.append(dict(k=c["k"], gris=gris, q=C.q_de_raw(c["q_raw"]), sentido=np.sign(np.array(c["q_raw"]) - previo), mobj=obj, mpx=px, obj=obj, px=px))
    base = MODELOS["geometria + flexion"]
    # 1) fotos con marca: la deteccion crece desde las marcas por homografia
    con = []
    for f in fotos:
        if len(f["mobj"]):
            obj, px, res = V.detectar(f["gris"], f["mobj"], f["mpx"].astype(float), PLANTILLA)
            if len(obj) >= 12 and np.sqrt(np.mean(res ** 2)) < 1.5:
                f["obj"], f["px"] = obj, px
                con.append(f)
    x = ajustar(base, con)
    r, _ = residuo(x, base, con)
    print(f"{len(fotos)} fotos | paso 1: {len(con)} fotos desde las marcas, error mediano del ajuste {np.median(np.hypot(*r.reshape(-1, 2).T)):.2f} px")
    # 2) todas las fotos: el ajuste predice donde buscar
    for vuelta in (1, 2):
        Tgc, Tbs, e = parametros(x, base)
        validas = []
        for f in fotos:
            Tbg = gripper(f["q"], e, f["sentido"])
            px_pred, z = C.proyectar(C.PUNTOS, Tbg, Tgc, Tbs)
            ok = C.visibles(px_pred, z, margen=1)
            if ok.sum() < 6:
                continue
            obj, px, res = V.detectar(f["gris"], C.PUNTOS[ok], px_pred[ok], PLANTILLA, semillas_fiables=False)
            if len(f["mobj"]):
                obj = np.vstack([f["mobj"], obj]); px = np.vstack([f["mpx"], px]); res = np.r_[np.zeros(len(f["mobj"])), res]
            if len(obj) >= 8 and np.sqrt(np.mean(res ** 2)) < 1.5:
                f["obj"], f["px"] = obj, px
                validas.append(f)
        x = ajustar(base, validas, x)
        r, _ = residuo(x, base, validas)
        err = np.hypot(*r.reshape(-1, 2).T)
        print(f"  paso 2.{vuelta}: {len(validas)} fotos, {sum(len(f['obj']) for f in validas)} puntos | error mediano {np.median(err):.2f} px, p95 {np.percentile(err, 95):.1f}")
    n_puntos = sum(len(f["obj"]) for f in validas)
    print(f"\n{len(validas)} fotos y {n_puntos} puntos para el ajuste\n")

    orden = np.random.default_rng(1).permutation(len(validas))
    grupos = np.array_split(orden, 6)
    print("VALIDACION con posturas que NO entraron en el ajuste (mm)")
    print(f"{'modelo':32s} {'sobre la hoja: media':>20s} {'p95':>6s} | {'punta del gripper: media':>24s} {'p95':>6s} {'max':>6s}")
    resultados, ajustes = {}, {}
    for nombre, extra in MODELOS.items():
        x0 = np.r_[x[:12], np.zeros(len(extra))]
        hoja, punta = [], []
        for g in grupos:
            xg = ajustar(extra, [f for i, f in enumerate(validas) if i not in g], x0)
            for i in g:
                mm, tip = error_pose(xg, extra, validas[i])
                hoja += list(mm); punta.append(tip)
        punta = np.array(punta)[~np.isnan(punta)]
        resultados[nombre] = dict(hoja_media=float(np.mean(hoja)), hoja_p95=float(np.percentile(hoja, 95)), punta_media=float(punta.mean()), punta_p95=float(np.percentile(punta, 95)), punta_max=float(punta.max()))
        r_ = resultados[nombre]
        print(f"{nombre:32s} {r_['hoja_media']:20.2f} {r_['hoja_p95']:6.2f} | {r_['punta_media']:24.2f} {r_['punta_p95']:6.2f} {r_['punta_max']:6.2f}", flush=True)
        ajustes[nombre] = ajustar(extra, validas, x0)
    print("\nPARAMETROS ajustados con todas las fotos")
    guardado = {}
    for nombre, extra in MODELOS.items():
        Tgc, Tbs, e = parametros(ajustes[nombre], extra)
        guardado[nombre] = dict(extra={k: float(v) for k, v in e.items()}, T_gripper_camara=Tgc.tolist(), T_base_hoja=Tbs.tolist())
        print(f"  {nombre:30s} " + " ".join(f"{k}={v:+.2f}" for k, v in e.items()) + f" | camara movida {np.linalg.norm(ajustes[nombre][3:6]):.1f} mm, {np.degrees(np.linalg.norm(ajustes[nombre][0:3])):.1f} deg | hoja z {Tbs[2, 3]:.1f} mm")
    mejor = "geometria + flexion"
    por = sorted(((float(np.mean(error_pose(ajustes[mejor], MODELOS[mejor], f)[0])), f["k"], len(f["obj"])) for f in validas), reverse=True)
    print("\nfotos que peor explica '%s' (mm, foto, puntos):" % mejor, [(round(a, 2), b, n) for a, b, n in por[:6]])
    np.savez(ses / "observaciones.npz", **{f"{f['k']}_{n}": f[n] for f in validas for n in ("q", "obj", "px", "sentido")})
    (ses / "calibracion.json").write_text(json.dumps(dict(modelos=guardado, validacion=resultados, fotos=len(validas), puntos=n_puntos), indent=1))
    (C.AQUI / "calibracion_ultima.json").write_text((ses / "calibracion.json").read_text())


if __name__ == "__main__":
    main()
