"""Medida del peon respecto a los pads en la imagen de la camara de muneca, por BANDA de filas (no centroide).
Para cada fila de la banda: borde interno del pad izquierdo/derecho (franja oscura pegada al rojo del pad) y extremos del peon blanco.
Devuelve el desplazamiento lateral (px y mm) = centro del peon - centro de los pads, medido solo donde cierran los pads (cuello/collar)."""
import cv2, numpy as np

def masks(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    # PEON = tono azulado-blanco (H~110, S 35-95, V 150-238). Los BRILLOS blancos del sol sobre el tablero/suelo (S<30, V~250) y la madera NO cumplen y ya no se confunden con la pieza
    white = (hsv[..., 0] > 100) & (hsv[..., 0] < 126) & (hsv[..., 1] > 18) & (hsv[..., 1] < 100) & (hsv[..., 2] > 130); roi = np.zeros_like(white); roi[:, 300:740] = True; white &= roi
    white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)) > 0                      # quita los aros finos del borde de los brillos (mismo tono que el peon)
    red = (((hsv[..., 0] < 8) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 150) & (hsv[..., 2] > 90))
    dark = hsv[..., 2] < 70
    return white, red, dark

def measure(im, rows=range(200, 251, 10), gap_mm_px=None, pad_gap_mm=35.9):
    white, red, dark = masks(im)
    k = np.ones((1, 61), np.uint8)
    near_red = cv2.dilate(red.astype(np.uint8), k) > 0                     # oscuro pegado (<30 px) a un pixel rojo = cara del pad
    pad_dark = dark & near_red
    out = []
    for v in rows:
        w = np.where(white[v])[0]
        if w.size < 40: continue
        # extremos del peon: tramo blanco mas largo de la fila
        runs = np.split(w, np.where(np.diff(w) > 6)[0] + 1); r = max(runs, key=len)
        x0, x1 = int(r[0]), int(r[-1])
        left = [x for x in np.where(pad_dark[v, :x0])[0]]; right = [x for x in np.where(pad_dark[v, x1:])[0] + x1]
        if not left or not right: continue
        pl, pr = max(left), min(right)
        out.append((v, pl, x0, x1, pr))
    if not out: return None
    a = np.array(out, float)
    pad_c = (a[:, 1] + a[:, 4]) / 2; paw_c = (a[:, 2] + a[:, 3]) / 2
    px_mm = np.median(a[:, 4] - a[:, 1]) / pad_gap_mm if gap_mm_px is None else gap_mm_px   # escala local aprox.: separacion de pads / apertura
    off_px = float(np.median(paw_c - pad_c)); off_std = float(np.std(paw_c - pad_c))
    return dict(rows=a, off_px=off_px, off_mm=off_px / px_mm, px_mm=float(px_mm), gapL=float(np.median(a[:, 2] - a[:, 1])), gapR=float(np.median(a[:, 4] - a[:, 3])),
                paw_w=float(np.median(a[:, 3] - a[:, 2])), off_std_px=off_std, nrows=len(a))

def centroid(im, u_lo=300, u_hi=740):
    """respaldo robusto para el HOVER (la pieza aun esta mas alla de las puntas de los pads): centroide de la silueta blanca completa (S<80, V>165), no del fragmento que ve detect_white"""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); m = ((hsv[..., 0] > 100) & (hsv[..., 0] < 126) & (hsv[..., 1] > 18) & (hsv[..., 1] < 100) & (hsv[..., 2] > 130)).astype(np.uint8) * 255
    roi = np.zeros_like(m); roi[:, u_lo:u_hi] = 255; m = cv2.bitwise_and(m, roi)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8)), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cnts = [c for c in cnts if cv2.contourArea(c) > 6000]
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea); M = cv2.moments(c); return dict(u=float(M["m10"] / M["m00"]), v=float(M["m01"] / M["m00"]), area=float(cv2.contourArea(c)))

def overlay(im, m, path, text=""):
    """guarda la imagen de la camara de muneca con la medida dibujada (pads azul, peon rojo, linea verde); el servidor la muestra en el navegador"""
    o = im.copy()
    if m is not None:
        for v, pl, x0, x1, pr in m["rows"].astype(int):
            cv2.line(o, (pl, v), (pr, v), (0, 255, 0), 1); cv2.circle(o, (pl, v), 4, (255, 0, 0), -1); cv2.circle(o, (pr, v), 4, (255, 0, 0), -1); cv2.circle(o, (x0, v), 4, (0, 0, 255), -1); cv2.circle(o, (x1, v), 4, (0, 0, 255), -1)
        text = text or f"BANDA: desplaz. {m['off_mm']:+.1f} mm | hueco izq {m['gapL']:.0f} / der {m['gapR']:.0f} px"
    cv2.putText(o, text or "banda: sin medida", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3); cv2.imwrite(path, o)

def measure_auto(im, pad_gap_mm=35.9):
    """banda ADAPTATIVA: 42-62 % de la altura de la silueta blanca (collar/cuello del peon) medida desde su parte alta; valida filas y ancho del peon (10-24 mm)"""
    white, _, _ = masks(im); white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0; n, lab, st, cen = cv2.connectedComponentsWithStats(white.astype(np.uint8))
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); t, h = int(st[k, cv2.CC_STAT_TOP]), int(st[k, cv2.CC_STAT_HEIGHT])
    if h < 60: return None
    rows = range(int(t + 0.42 * h), int(t + 0.62 * h) + 1, 6)
    m = measure(im, rows=rows, pad_gap_mm=pad_gap_mm)
    if m is None or len(m["rows"]) < 3: return None
    if not (6.0 <= m["paw_w"] / m["px_mm"] <= 24.0): return None
    # confianza 0..1: filas validas, dispersion del desplazamiento entre filas y ancho plausible del peon a esa altura
    m["conf"] = float(min(1.0, m["nrows"] / 6.0) * np.clip(1.0 - m["off_std_px"] / 25.0, 0.2, 1.0) * (1.0 if 7.0 <= m["paw_w"] / m["px_mm"] <= 21.0 else 0.5))
    return m

if __name__ == "__main__":
    import sys
    im = cv2.imread(sys.argv[1]); m = measure_auto(im)
    if m is None: raise SystemExit("sin medida")
    print("filas (v, padL, pawn x0, x1, padR):"); print(np.round(m["rows"]).astype(int))
    print(f"desplazamiento lateral = {m['off_px']:+.1f} px = {m['off_mm']:+.2f} mm (escala {m['px_mm']:.1f} px/mm); hueco izq {m['gapL']:.0f} px, der {m['gapR']:.0f} px; ancho peon {m['paw_w']:.0f} px = {m['paw_w']/m['px_mm']:.1f} mm")
    o = im.copy()
    for v, pl, x0, x1, pr in m["rows"].astype(int):
        cv2.line(o, (pl, v), (pr, v), (0, 255, 0), 1); cv2.circle(o, (pl, v), 4, (255, 0, 0), -1); cv2.circle(o, (pr, v), 4, (255, 0, 0), -1); cv2.circle(o, (x0, v), 4, (0, 0, 255), -1); cv2.circle(o, (x1, v), 4, (0, 0, 255), -1)
    cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else "vs_band_overlay.jpg", o)
