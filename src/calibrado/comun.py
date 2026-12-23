"""Geometria comun de la calibracion con camara de muneca: FK del cuerpo gripper (mm), camara, hoja."""
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

AQUI = Path(__file__).resolve().parent
PROY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROY / "control")]
from mirror_raw_readonly import ARM, CAL, to_model      # noqa: E402
from random_squares import q_to_raw                     # noqa: E402
from so101_kin import SO101Kin, load_config             # noqa: E402

cfg = load_config()
kin = SO101Kin(cfg=cfg)
cal = json.loads(CAL.read_text())
HOJA = json.loads((AQUI / "hoja.json").read_text())
PUNTOS = np.array([[x, y, 0.0] for x, y in HOJA["puntos_mm"].values()])
NOMBRES = list(HOJA["puntos_mm"])
MARCAS = {int(i): np.c_[np.array(v, float), np.zeros(4)] for i, v in HOJA["esquinas_mm"].items()}
fs = cv2.FileStorage(str(PROY.parent / "calibration/intrinsics_wrist.yaml"), cv2.FILE_STORAGE_READ)
K, D = fs.getNode("K").mat(), fs.getNode("D").mat()
ANCHO, ALTO = 1280, 720
# zonas de la imagen tapadas por los dedos (la camara va fija a la pinza)
DEDOS = [np.array(p, np.int32) for p in ([(20, 0), (250, 0), (310, 265), (275, 345), (215, 345)], [(800, 0), (1030, 0), (840, 345), (765, 340), (740, 205)])]
MASCARA = np.zeros((ALTO, ANCHO), np.uint8)
for p_ in DEDOS:
    cv2.fillConvexPoly(MASCARA, cv2.convexHull(p_), 1)
GRIPPER_BODY = kin.model.body("gripper").id


def T(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.ravel(t)
    return M


def gripper(q):
    """Pose del cuerpo gripper en la base (4x4, mm)."""
    kin._set(q)
    d = kin.data
    return T(d.xmat[GRIPPER_BODY].reshape(3, 3), d.xpos[GRIPPER_BODY] * 1000)


def q_de_raw(raw):
    return to_model({**dict(zip(ARM, raw)), "gripper": 1921}, cfg, None)[:5]


def raw_de_q(q):
    r = q_to_raw(q, cfg, cal)
    return [int(r[n]) for n in ARM]


def inicial():
    """Extrinseca de partida (14-nov) y pose de la hoja deducida de la primera foto en PLAY."""
    Tgc = np.load(AQUI / "extrinseca_14nov.npz")["T_cg"]
    u = json.loads((AQUI / "ultima_pose.json").read_text())
    Tcs = T(cv2.Rodrigues(np.array(u["rvec"]))[0], u["tvec"])
    Tbs = gripper(q_de_raw([2053, 1881, 2014, 3080, 2062])) @ Tgc @ Tcs
    return Tgc, Tbs


def proyectar(puntos_hoja, Tbg, Tgc, Tbs):
    """-> pixeles (n,2), profundidad (n,)"""
    Tcs = np.linalg.inv(Tbg @ Tgc) @ Tbs
    pc = puntos_hoja @ Tcs[:3, :3].T + Tcs[:3, 3]
    px = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    return px, pc[:, 2]


def visibles(px, z, margen=25):
    ok = (z > 60) & (px[:, 0] > margen) & (px[:, 0] < ANCHO - margen) & (px[:, 1] > margen) & (px[:, 1] < ALTO - margen)
    ok[ok] = MASCARA[px[ok, 1].astype(int), px[ok, 0].astype(int)] == 0
    return ok
