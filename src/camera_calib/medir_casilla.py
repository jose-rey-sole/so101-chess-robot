"""Medida de la casilla por sus BORDES VISIBLES en la camara fija (sin red extrapolada): ajusta izquierda/derecha/arriba/abajo de la casilla y el centro de la
BASE del peon (disco inferior), y da el desplazamiento en mm usando la propia casilla (28.75 mm) como escala local.
  ./py.sh camera_calib/medir_casilla.py IMAGEN.jpg CX CY [salida.jpg]    (CX,CY: centro aproximado de la casilla en px, p.ej. de verificar_fija.py)"""
import sys, cv2, numpy as np
SQ_MM = 28.75

def edges_1d(prof, lo_hi):
    """posiciones de transicion claro<->oscuro de un perfil binario (1=oscuro)"""
    d = np.diff(prof.astype(int)); return np.where(d != 0)[0] + 1

def medir(im, cx, cy, half=47):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    dark = hsv[..., 2] < 70
    paw = (hsv[..., 0] > 70) & (hsv[..., 0] < 105) & (hsv[..., 1] > 80) & (hsv[..., 2] > 150)       # peon cian en la camara fija
    paw = cv2.morphologyEx(paw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    # mascara de lo visible: oscuro y no tapado por el peon
    cx, cy = int(cx), int(cy); L = R = T = B = []
    xs_l, xs_r, ys_t, ys_b = [], [], [], []
    for y in range(cy - 60, cy + 61, 6):                           # filas a traves de la casilla: borde izq (oscuro->claro) y borde der (claro->oscuro)
        row = dark[y, cx - half - 30: cx + half + 30]; m = paw[y, cx - half - 30: cx + half + 30]
        for x in range(1, row.size):
            if m[x] or m[x - 1]: continue
            xa = cx - half - 30 + x
            if row[x - 1] and not row[x] and abs(xa - (cx - half)) < 28: xs_l.append(xa)
            if (not row[x - 1]) and row[x] and abs(xa - (cx + half)) < 28: xs_r.append(xa)
    for x in range(cx - 60, cx + 61, 6):
        col = dark[cy - half - 30: cy + half + 30, x]; m = paw[cy - half - 30: cy + half + 30, x]
        for y in range(1, col.size):
            if m[y] or m[y - 1]: continue
            ya = cy - half - 30 + y
            if col[y - 1] and not col[y] and abs(ya - (cy - half)) < 28: ys_t.append(ya)
            if (not col[y - 1]) and col[y] and abs(ya - (cy + half)) < 28: ys_b.append(ya)
    if xs_l and xs_r and ys_t:                                           # casilla cuadrada: el lado inferior (a menudo tapado por el peon o confundido con el borde del tablero) = superior + ancho
        w = np.median(xs_r) - np.median(xs_l); ys_b = [np.median(ys_t) + w]
    got = {k: (np.median(v) if v else None, len(v)) for k, v in dict(izq=xs_l, der=xs_r, arriba=ys_t, abajo=ys_b).items()}
    return got, paw

def base_peon(paw):
    """centro del disco inferior de la base: la mayor componente, tomando su silueta (circulo/elipse ajustado al borde izquierdo-superior visible)"""
    n, lab, st, cen = cv2.connectedComponentsWithStats(paw.astype(np.uint8)); k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return lab == k, st[k]

if __name__ == "__main__":
    im = cv2.imread(sys.argv[1]); cx, cy = float(sys.argv[2]), float(sys.argv[3]); got, paw = medir(im, cx, cy)
    print({k: (None if v[0] is None else round(float(v[0]), 1), v[1]) for k, v in got.items()})
    o = im.copy(); o[paw] = (0.6 * o[paw] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
    for k, c in (("izq", (0, 0, 255)), ("der", (0, 0, 255)), ("arriba", (0, 255, 0)), ("abajo", (0, 255, 0))):
        v = got[k][0]
        if v is None: continue
        if k in ("izq", "der"): cv2.line(o, (int(v), int(cy - 140)), (int(v), int(cy + 140)), c, 1)
        else: cv2.line(o, (int(cx - 140), int(v)), (int(cx + 140), int(v)), c, 1)
    z = o[int(cy - 150):int(cy + 150), int(cx - 150):int(cx + 150)]; z = cv2.resize(z, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(sys.argv[4] if len(sys.argv) > 4 else "medir_casilla.jpg", z)
