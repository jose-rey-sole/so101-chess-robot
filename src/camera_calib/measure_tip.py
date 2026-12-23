#!/usr/bin/env python3
"""MIDE donde estan las PUNTAS de los pads respecto al centro de un ArUco de 30 mm (id 5) pegado en el centro de una casilla, con la camara de muneca.
  ./py.sh camera_calib/measure_tip.py d4 [--image f.jpg --q_deg 0 0 0 0 0] [--tip_z_mm Z]     (solo lee encoders; NO mueve el robot)
Metodo: PnP del marcador (K,D, lado 30 mm) -> pose de la camara en el marco del marcador; las 2 puntas rojas (pixel mas bajo de cada pad) se des-distorsionan y su
rayo se corta con el plano a la ALTURA de la punta (FK) sobre el tablero (el paralaje queda corregido, y como la punta esta cerca del plano del marcador el error
de pose del PnP casi no influye). El giro del marco del marcador al mundo (multiplo de 90 deg) se elige con la orientacion de la camara segun FK (eje x de la imagen).
Salida: offset de la punta (punto medio de las dos) respecto al centro del marcador en ejes MUNDO (+X derecha desde la base, +Y hacia el tablero), en mm.
Supone el marcador centrado en la casilla (el borde negro coincide con el de la casilla) y el centro de casilla del modelo (chess_board, plays: black)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2, mujoco
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from chess_board import Board
from mirror_raw_readonly import IDS, CAL, to_model
from localize_platform import load_intrinsics
import handeye_capture as H
S = 30.0; TOP = 10.0; MID = 5

def find_tips(img):
    """2 puntas de pad: pixel mas bajo de cada una de las 2 manchas rojas mas grandes (umbrales relajados: el rojo se ve oscuro con poca luz)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (165, 110, 70), (179, 255, 255)) | cv2.inRange(hsv, (0, 110, 70), (8, 255, 255))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted([c for c in cnts if cv2.contourArea(c) > 2500], key=cv2.contourArea, reverse=True)[:2]
    if len(cnts) < 2: return None, m
    tips = np.array([c[c[:, 0, 1].argmax()][0] for c in cnts], np.float64); tips = tips[np.argsort(tips[:, 0])]
    # la pieza toca con la CARA NEGRA INTERIOR del pad (a la derecha del pad izquierdo / a la izquierda del derecho), no con el borde rojo: se avanza hacia el centro por la fila de la punta mientras sea oscuro
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); out = []
    for k, t in enumerate(tips):
        y = int(t[1]) - 10; x = int(t[0]); step = 1 if k == 0 else -1
        row = np.where(m[y] > 0)[0]; row = row[(row > 0)]
        x0 = int(row.max() if k == 0 else row.min()) if len(row) else x            # borde interior del rojo en esa fila (rojo de ese pad)
        xe = x0
        for dx in range(0, 90):
            xx = x0 + step * dx
            if not (0 <= xx < g.shape[1]) or g[y, xx] > 75 and dx > 3: break
            xe = xx
        out.append([float(xe), float(t[1])])
    return np.array(out), m

def _decode_candidate(g, quad, ref):
    """Decodifica un cuadrilatero rechazado por el detector estandar (poco contraste/brillo): muestrea la rejilla 6x6 y umbraliza con la referencia del propio borde."""
    N = 240; best = None
    for sh in range(4):
        q = np.roll(quad, sh, 0).astype(np.float32); M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [N, 0], [N, N], [0, N]])); w = cv2.warpPerspective(g, M, (N, N)).astype(np.float64)
        cells = np.array([[w[r * 40 + 10:r * 40 + 30, c * 40 + 10:c * 40 + 30].mean() for c in range(6)] for r in range(6)])
        ring = np.r_[cells[0], cells[-1], cells[1:-1, 0], cells[1:-1, -1]]; black = np.median(ring); inner = cells[1:-1, 1:-1]; white = np.percentile(inner, 90)
        if white - black < 25: continue
        bits = (cells > black + 0.5 * (white - black)).astype(int); bits[0, :] = bits[-1, :] = bits[:, 0] = bits[:, -1] = 0
        err = int((bits != ref).sum())
        if best is None or err < best[0]: best = (err, sh)
    return best

def detect_id(img, mid=MID):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); ref = (cv2.aruco.generateImageMarker(d, mid, 6, borderBits=1) > 128).astype(int)
    rejected = []
    for g in (g0, cv2.createCLAHE(3.0, (8, 8)).apply(g0), (255.0 * (g0 / 255.0) ** 0.5).astype(np.uint8)):
        for win in (43, 75, 103):
            p = cv2.aruco.DetectorParameters(); p.adaptiveThreshWinSizeMax = win; p.minMarkerPerimeterRate = 0.01; p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            c, ids, rej = cv2.aruco.ArucoDetector(d, p).detectMarkers(g)
            if ids is not None:
                for i, q in zip(ids.flatten(), c):
                    if int(i) == mid: return q[0].astype(np.float64)
            rejected += [r[0] for r in rej]
    # respaldo: decodificar a mano los candidatos con contorno cuadrado y tamano razonable
    best = None
    for quad in rejected:
        area = cv2.contourArea(quad.astype(np.float32))
        if area < 4000: continue
        r = None
        for gg in (g0, np.clip(128.0 * g0 / (cv2.GaussianBlur(g0.astype(np.float32), (0, 0), 25) + 1.0), 0, 255).astype(np.uint8)):       # 2o intento: aplanando el reflejo
            rr = _decode_candidate(gg, quad, ref)
            if rr is not None and (r is None or rr[0] < r[0]): r = rr
        if r is not None and r[0] <= 2 and (best is None or r[0] < best[0]): best = (r[0], np.roll(quad, r[1], 0))
    if best is None: return None
    q = best[1].astype(np.float32).reshape(-1, 1, 2); cv2.cornerSubPix(g0, q, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)); return q.reshape(4, 2).astype(np.float64)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("square"); ap.add_argument("--image", default=None); ap.add_argument("--q_deg", type=float, nargs=5, default=None)
    ap.add_argument("--gap_mm", type=float, default=None, help="separacion de pads (si no se lee del gripper)"); ap.add_argument("--port", default="/dev/ttyACM0"); ap.add_argument("--save", default=None); a = ap.parse_args()
    cfg = load_config(); kin = SO101Kin(cfg=cfg); geo = H.Geo(kin); K, D, _, _ = load_intrinsics("wrist"); board = Board(cfg, cfg["real_robot"].get("plays", "white"))
    cal = json.loads(CAL.read_text())
    gap_known = a.gap_mm
    if a.q_deg: q = np.radians(a.q_deg)
    else:
        from random_squares import Driver
        d = Driver(a.port)
        try:
            raws = [{n: d.r2(i, 56) for n, i in IDS.items()} for _ in range(5)]
        finally: d.close()
        raws = [r for r in raws if all(v is not None for v in r.values())]; gap_known = 0.8 + 14.4 * (3917.8 - float(np.mean([r['gripper'] for r in raws]))) * 2 * np.pi / 4096; q = np.mean([to_model({**{n: float(v) for n, v in r.items()}}, cfg, cal)[:5] for r in raws], 0)
    img = cv2.imread(a.image) if a.image else H.grab_wrist()
    if a.save: cv2.imwrite(a.save, img)
    corners = detect_id(img)
    if corners is None: raise SystemExit("no veo el ArUco id 5 en la imagen de la camara de muneca")
    Rg, tg = geo.gripper(q); Rx, tx = geo.nominal_cam2gripper(); Rc_w = Rg @ Rx; C_w = Rg @ tx + tg           # camara segun FK + prior (solo para elegir solucion y giro)
    obj = np.array([[-S / 2, S / 2, 0], [S / 2, S / 2, 0], [S / 2, -S / 2, 0], [-S / 2, -S / 2, 0]], np.float64)
    ok, rvs, tvs, errs = cv2.solvePnPGeneric(obj, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    cands = []
    for rv, tv, e in zip(rvs, tvs, errs):
        Rm, _ = cv2.Rodrigues(rv)                                   # marcador->camara
        Cm = (-Rm.T @ tv).ravel()
        if Cm[2] > 0: cands.append((float(np.arccos(np.clip(abs((Rm.T[:, 2])[2]) , 0, 1))), Rm, tv, float(e)))
    if not cands: raise SystemExit("PnP del marcador sin solucion con camara sobre el plano")
    tilt_pred = float(np.arccos(np.clip(abs(Rc_w[2, 2]), 0, 1)))
    cands.sort(key=lambda c: abs(c[0] - tilt_pred)); _, Rm, tv, e = cands[0]
    print(f"marcador id{MID}: reproyeccion PnP {e:.2f} px | distancia camara-marcador {np.linalg.norm(tv):.0f} mm | soluciones {len(cands)} (elegida por inclinacion de la FK)")
    # giro marco marcador -> mundo (multiplo de 90): eje x de la imagen, proyeccion horizontal
    xm = (Rm.T @ np.array([1.0, 0, 0]))           # eje x de la camara en el marco del marcador
    xw = Rc_w[:, 0]
    a_m = np.arctan2(xm[1], xm[0]); a_w = np.arctan2(xw[1], xw[0]); k = int(np.round(((a_w - a_m) + 2 * np.pi) % (2 * np.pi) / (np.pi / 2))) % 4
    ang = k * np.pi / 2; Rz = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    resid = np.degrees(((a_w - a_m) - ang + np.pi) % (2 * np.pi) - np.pi); print(f"giro marcador->mundo {k*90} deg (desajuste con la orientacion FK {resid:+.0f} deg)")
    # puntas rojas
    tips, mask = find_tips(img)
    if tips is None: raise SystemExit("no encuentro las 2 puntas rojas de los pads en la imagen")
    kin._set(q); tipz = float(kin.data.site_xpos[kin.model.site("tip").id][2] * 1000); tipxy_fk = kin.data.site_xpos[kin.model.site("tip").id][:2] * 1000
    h = tipz - TOP
    und = cv2.undistortPoints(tips.reshape(-1, 1, 2), K, D).reshape(-1, 2); Cm = (-Rm.T @ tv).ravel(); pts = []
    for u in und:
        ray = Rm.T @ np.array([u[0], u[1], 1.0]); s = (h - Cm[2]) / ray[2]; pts.append((Cm + s * ray)[:2])
    pts = np.array(pts); mid = pts.mean(0); gap = float(np.linalg.norm(pts[0] - pts[1]))
    off_w = Rz @ mid; center = np.array(board.square_center(a.square)[:2], float) * 1000.0
    tip_meas_w = center + off_w
    # variante B: escala por la SEPARACION CONOCIDA de los pads (independiente de la altura FK): profundidad Z de las puntas = gap / |n1 - n2|
    if gap_known:
        Z = gap_known / np.linalg.norm(und[0] - und[1]); Pc = np.array([[u[0] * Z, u[1] * Z, Z] for u in und]); Pm = (Rm.T @ (Pc.T - tv)).T; midB = Pm[:, :2].mean(0); zB = float(Pm[:, 2].mean())
        offB = Rz @ midB
        print(f"[B] separacion de pads conocida {gap_known:.1f} mm -> profundidad de las puntas {Z:.0f} mm | altura de la punta sobre el marcador: {zB:.1f} mm (FK dice {h:.1f}) | OFFSET punta-centro: dx={offB[0]:+.1f} dy={offB[1]:+.1f} mm")
    print(f"[A] altura de la punta sobre el tablero (FK): {h:.1f} mm | separacion de las puntas medida: {gap:.1f} mm")
    print(f"centro de casilla {a.square} (modelo): ({center[0]:.1f}, {center[1]:.1f}) mm")
    print(f"punta segun FK:   ({tipxy_fk[0]:.1f}, {tipxy_fk[1]:.1f}) mm  -> error FK vs casilla: ({tipxy_fk[0]-center[0]:+.1f}, {tipxy_fk[1]-center[1]:+.1f}) mm")
    print(f"punta MEDIDA:     ({tip_meas_w[0]:.1f}, {tip_meas_w[1]:.1f}) mm  -> OFFSET real punta-centro: dx={off_w[0]:+.1f}  dy={off_w[1]:+.1f} mm")
    print(f"discrepancia FK - medida (error de la cinematica/calibracion): ({tipxy_fk[0]-tip_meas_w[0]:+.1f}, {tipxy_fk[1]-tip_meas_w[1]:+.1f}) mm")
    vis = img.copy(); cv2.polylines(vis, [corners.astype(int)], True, (0, 255, 0), 2)
    for t in tips: cv2.circle(vis, (int(t[0]), int(t[1])), 8, (255, 0, 255), 2)
    out = ROOT / "reports/phase5_handeye" / f"tip_{a.square}.jpg"; cv2.imwrite(str(out), vis); print("imagen anotada:", out)

if __name__ == "__main__": main()
