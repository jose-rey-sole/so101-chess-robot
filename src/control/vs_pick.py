#!/usr/bin/env python3
"""SERVO VISUAL (hito 1): centrado LATERAL de la pieza entre los pads con la camara de muneca, antes de bajar a agarrar.
  ./py.sh control/vs_pick.py            # solo MIDE: error lateral de la pieza respecto al punto medio de los pads (no mueve el robot)
  ./py.sh control/vs_pick.py --go       # corrige hasta que el error baje de --tol_mm (lazo cerrado, pasos limitados, guardas de go_square)
Percepcion: pieza BLANCA = mancha de brillo alto y saturacion baja entre las caras interiores de los pads (columnas fijas en la imagen porque la camara es solidaria con
el gripper). Error u = u_pieza - u_medio_pads (px) -> mm con la separacion conocida de los pads (escala local) -> desplazamiento a lo largo del eje 'derecha de la imagen' del
mundo (FK + extrinseca). El punto fijo del lazo NO depende de la escala (solo la velocidad de convergencia).
Seguridad: |paso| <= --max_step_mm, <= --iters iteraciones, parada si la pieza no se ve o el error crece, cada paso lo ejecuta go_square (guardas de corriente/temperatura)."""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "camera_calib"))
from so101_kin import SO101Kin, load_config
from mirror_raw_readonly import IDS, CAL, to_model
from random_squares import Driver
import handeye_capture as H
U_L, U_R = 330, 700                                   # caras interiores de los pads en la imagen (1280x720) con la apertura usada (35.9 mm); medidas en las fotos de agarre

def detect_white(img, save=None):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); v, s = hsv[..., 2], hsv[..., 1]
    m = ((v > 190) & (s < 55)).astype(np.uint8) * 255; roi = np.zeros_like(m); roi[:, U_L - 20:U_R + 20] = 255; m = cv2.bitwise_and(m, roi)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cnts = [c for c in cnts if cv2.contourArea(c) > 6000]
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea); M = cv2.moments(c); x, y, w, h = cv2.boundingRect(c)
    if x < 5 or x + w > img.shape[1] - 5: return None
    cu = M["m10"] / M["m00"]; cv_ = M["m01"] / M["m00"]; (xc, yc), r = cv2.minEnclosingCircle(c)
    if save: vis = img.copy(); cv2.drawContours(vis, [c], -1, (0, 255, 0), 3); cv2.line(vis, (int((U_L + U_R) / 2), 0), (int((U_L + U_R) / 2), 720), (255, 0, 255), 2); cv2.circle(vis, (int(cu), int(cv_)), 8, (0, 255, 255), -1); cv2.imwrite(save, vis)
    return dict(u=float(cu), v=float(cv_), width=float(w), area=float(cv2.contourArea(c)))

def state(port):
    cfg = load_config(); cal = json.loads(CAL.read_text()); d = Driver(port)
    try: raw = {n: d.r2(i, 56) for n, i in IDS.items()}
    finally: d.close()
    kin = SO101Kin(cfg=cfg); geo = H.Geo(kin); q = to_model({**{n: float(v) for n, v in raw.items()}}, cfg, cal)[:5]; p, R = kin.fk(q); Rg, tg = geo.gripper(q); Rx, tx = geo.nominal_cam2gripper()
    xr = (Rg @ Rx)[:, 0]; xh = np.array([xr[0], xr[1], 0.0]); xh /= np.linalg.norm(xh)
    return p * 1000.0, float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1)))), xh[:2]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--go", action="store_true"); ap.add_argument("--iters", type=int, default=4); ap.add_argument("--tol_mm", type=float, default=0.8)
    ap.add_argument("--gain", type=float, default=0.7); ap.add_argument("--max_step_mm", type=float, default=6.0); ap.add_argument("--gap_mm", type=float, default=35.9); ap.add_argument("--port", default="/dev/ttyACM0"); ap.add_argument("--image", default=None)
    a = ap.parse_args(); scale = (U_R - U_L) / a.gap_mm * 1.08; prev = None   # px/mm en el plano de la pieza (algo mas cerca de la camara que las puntas de los pads)
    for it in range(a.iters + 1):
        img = cv2.imread(a.image) if a.image else H.grab_wrist(); det = detect_white(img, save=str(ROOT / "reports/phase5_handeye/vs_pick_ultima.jpg"))
        if det is None: raise SystemExit("no veo la pieza blanca entre los pads (imagen en reports/phase5_handeye/vs_pick_ultima.jpg)")
        err_px = det["u"] - (U_L + U_R) / 2; err_mm = err_px / scale
        print(f"iter {it}: pieza en u = {det['u']:.0f} px, punto medio de los pads {int((U_L+U_R)/2)} px -> error lateral {err_px:+.0f} px = {err_mm:+.1f} mm (ancho de la pieza {det['width']:.0f} px)")
        if abs(err_mm) < a.tol_mm: print("CENTRADO (< %.1f mm)" % a.tol_mm); return
        if not a.go or it == a.iters: print("fin (sin mover)" if not a.go else "iteraciones agotadas"); return
        if prev is not None and abs(err_mm) > abs(prev) * 1.3: raise SystemExit("el error crece: paro")
        prev = err_mm; tcp, tilt, xh = state(a.port); step = float(np.clip(a.gain * err_mm, -a.max_step_mm, a.max_step_mm)); tgt = tcp + np.r_[xh * step, 0.0]
        print(f"   TCP {np.round(tcp,1)} inclinacion {tilt:.0f} deg -> mover {step:+.1f} mm a lo largo de ({xh[0]:+.2f},{xh[1]:+.2f}) -> {np.round(tgt,1)}")
        cmd = [str(ROOT / "py.sh"), str(ROOT / "control/go_square.py"), "--xyz", *[f"{v:.2f}" for v in tgt], "--tilt_deg", f"{round(tilt)}", "--min_clear_mm", "12", "--go"]
        r = subprocess.run(cmd, capture_output=True, text=True); tail = (r.stdout.strip().splitlines() or [""])[-1]; print("   go_square:", tail)
        if r.returncode != 0: raise SystemExit("go_square fallo: " + (r.stdout + r.stderr)[-400:])
        time.sleep(0.8)

if __name__ == "__main__": main()
