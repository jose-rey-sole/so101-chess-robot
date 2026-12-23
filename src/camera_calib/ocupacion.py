#!/usr/bin/env python3
"""OCUPACION DEL TABLERO por RESTA DE FONDO (independiente del color de la pieza): compara la imagen de la camara fija con la del tablero VACIO (reports/phase5_handeye/tablero_vacio.png, brazo aparcado),
normalizando el brillo, y agrupa las diferencias en piezas. El color (blanca/negra) se decide aparte por la luminosidad de la pieza. Sirve para piezas negras sobre casillas negras, donde el color no basta.
  ./py.sh camera_calib/ocupacion.py [--image f.jpg] [--guardar salida.jpg]        # imprime el tablero: B = blanca, N = negra, . = vacia
  python: from ocupacion import detectar_piezas"""
import sys, argparse, urllib.request
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control"))
from verificar_fija import centers
REF = ROOT / "reports/phase5_handeye/tablero_vacio.png"; LAT = ROOT / "reports/phase5_handeye/lattice_fija_px.npy"
UMBRAL = ROOT / "reports/phase5_handeye/umbral_color.json"

def usar_referencia(carpeta):
    global REF, LAT, UMBRAL
    fondo = carpeta / "tablero_vacio.png"
    reticula = carpeta / "lattice_fija_px.npy"
    if not fondo.is_file() or not reticula.is_file():
        raise ValueError(f"Falta el fondo o la retícula en {carpeta}")
    REF, LAT, UMBRAL = fondo, reticula, carpeta / "umbral_color.json"

def fetch(url="http://127.0.0.1:8766/fixed_raw.jpg"): return cv2.imdecode(np.frombuffer(urllib.request.urlopen(url, timeout=5).read(), np.uint8), cv2.IMREAD_COLOR)

def board_mask(shape):
    P = np.load(LAT).reshape(-1, 2); hull = cv2.convexHull(P.astype(np.float32)); m = np.zeros(shape[:2], np.uint8)
    c = hull.reshape(-1, 2).mean(0); hull = (c + (hull.reshape(-1, 2) - c) * 1.20).astype(np.int32)          # las 49 esquinas interiores + un cuadro de margen por lado
    cv2.fillConvexPoly(m, hull, 255); return m > 0

def validar_encuadre_imantado(imagen):
    """Comprueba el patrón verde/amarillo donde la superficie sigue visible."""
    ref = cv2.imread(str(REF))
    if ref is None or ref.shape != imagen.shape:
        raise RuntimeError("La resolución de la fija difiere de la referencia del tablero")
    _, proyeccion = centers(np.load(LAT))
    paso = 24
    escala = np.array([[paso, 0, paso], [0, paso, paso], [0, 0, 1]])
    rectificar = escala @ np.linalg.inv(proyeccion)

    def colores(img):
        plano = cv2.warpPerspective(img, rectificar, (8 * paso, 8 * paso))
        tono, saturacion, valor = np.moveaxis(cv2.cvtColor(plano, cv2.COLOR_BGR2HSV), -1, 0)
        verde = (tono >= 44) & (tono < 80) & (saturacion > 120) & (valor > 92)
        amarillo = (tono >= 10) & (tono < 43) & (saturacion > 95) & (valor > 87)
        return verde, verde | amarillo

    verde_ref, visible_ref = colores(ref)
    verde, visible = colores(imagen)
    filas, columnas = np.indices(verde.shape) % paso
    interior = (filas >= 3) & (filas < paso - 3) & (columnas >= 3) & (columnas < paso - 3)
    comparables = interior & visible_ref & visible
    cobertura = comparables.sum() / interior.sum()
    if cobertura < .35:
        raise RuntimeError("Cámara fija: no se ve superficie suficiente para verificar el encuadre")
    desacuerdo = np.mean(verde[comparables] != verde_ref[comparables])
    if desacuerdo > .12:
        raise RuntimeError(f"Cámara fija: la retícula ya no coincide con el tablero ({desacuerdo:.0%} de desacuerdo); recalibra el encuadre")

def detectar_piezas(img, thr=22.0, min_area=2000):
    # thr en las unidades de 'diff' (~ % de cambio relativo de brillo/tono)
    ref = cv2.imread(str(REF)); bm = board_mask(img.shape)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 2).astype(np.float32) + 8.0
    lr = np.log(blur(img) / blur(ref))                                                                         # cociente (luz multiplicativa): robusto a cambios de iluminacion global que NO son iguales en casillas claras y oscuras
    for ch in range(3): lr[..., ch] -= np.median(lr[..., ch][bm])                                              # quita el cambio global de brillo/tono por canal
    diff = np.sqrt((lr ** 2).sum(-1)) * 100.0 / 3.0 * 1.7; mask = ((diff > thr) & bm).astype(np.uint8) * 255
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab_, st, cen = cv2.connectedComponentsWithStats(mask); P = np.load(LAT); C, _ = centers(P); out = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < min_area: continue
        pts = (lab_ == k); u, v = cen[k]; sq = min(C, key=lambda s: np.hypot(*(np.array(C[s]) - (u, v)))); lum = float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0][pts]))
        out.append(dict(casilla=f"{sq[0]}{sq[1]}", centro_px=(float(u), float(v)), area=int(st[k, cv2.CC_STAT_AREA]), luminosidad=lum, color="blanca" if lum > 120 else "negra"))
    return out, diff, mask

def blob_por_resta(img, near_px, rad=120):
    """(centroide, contorno) de la pieza mas cercana a near_px segun la resta de fondo (no depende del color); None si no hay"""
    _, _, mask = detectar_piezas(img); n, lab_, st, cen = cv2.connectedComponentsWithStats(mask); best = None
    for k in range(1, n):
        d = np.hypot(*(cen[k] - np.asarray(near_px)))
        if d < rad and st[k, cv2.CC_STAT_AREA] > 900 and (best is None or d < best[0]): best = (d, k)
    if best is None: return None
    cnts, _ = cv2.findContours((lab_ == best[1]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); c = max(cnts, key=cv2.contourArea); M = cv2.moments(c)
    return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]), c

def umbral_color():
    """umbral de luminosidad claro/oscuro calibrado al empezar la partida (control/jugar.py); 145 si no hay calibracion."""
    try:
        import json; return float(json.loads(UMBRAL.read_text())["umbral"])
    except Exception: return 145.0


def luminosidades(img, parche=0.5):
    """luminosidad L (mediana de lo que cambio respecto al tablero vacio) de cada casilla."""
    _, det = ocupacion_por_casilla(img, parche=parche, devolver_lum=True); return det


def ocupacion_por_casilla(img, thr=22.0, frac_min=0.45, parche=0.5, devolver_lum=False):
    """dict casilla -> 'B' / 'N' / None mirando el PARCHE CENTRAL de cada casilla (parche = fraccion del lado) en el mapa de diferencia con el tablero vacio: no funde piezas contiguas (cada casilla se decide sola).
    Color: 'B' si en el parche domina el cian de las piezas claras (tono 80-105), 'N' si no. Devuelve (ocupacion, detalle{casilla: (fraccion_cambiada, brillo_mediano)})"""
    ref = cv2.imread(str(REF)); bm = board_mask(img.shape); blur = lambda x: cv2.GaussianBlur(x, (0, 0), 2).astype(np.float32) + 8.0; lr = np.log(blur(img) / blur(ref))
    for ch in range(3): lr[..., ch] -= np.median(lr[..., ch][bm])
    diff = np.sqrt((lr ** 2).sum(-1)) * 100.0 / 3.0 * 1.7; ch_ = diff > thr; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); cian = (hsv[..., 0] > 80) & (hsv[..., 0] < 105) & (hsv[..., 1] > 40)
    luminancia = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    P = np.load(LAT); _, Hh = centers(P); lat = lambda s_, t_: (lambda w: w[:2] / w[2])(Hh @ np.array([s_, t_, 1.0])); occ, det, lums = {}, {}, {}
    umbral = umbral_color()
    for f_ in range(8):
        for r_ in range(8):
            a_ = (1 - parche) / 2; q = np.array([lat(f_ - 1 + a_, r_ - 1 + a_), lat(f_ - a_, r_ - 1 + a_), lat(f_ - a_, r_ - a_), lat(f_ - 1 + a_, r_ - a_)], np.int32); m = np.zeros(img.shape[:2], np.uint8); cv2.fillConvexPoly(m, q, 1); m = m > 0
            fr = float(ch_[m].mean()); vv = hsv[..., 2][m & ch_]; fc = float(np.median(vv)) if vv.size else 0.0; ll = luminancia[m & ch_]; lum = float(np.median(ll)) if ll.size else 0.0; lums[f"{'abcdefgh'[f_]}{8 - r_}"] = lum; sq = f"{'abcdefgh'[f_]}{8 - r_}"; det[sq] = (round(fr, 2), round(fc, 2)); occ[sq] = None if fr < frac_min else ("B" if lum > umbral else "N")
    return (occ, lums) if devolver_lum else (occ, det)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--image"); ap.add_argument("--guardar"); ap.add_argument("--thr", type=float, default=22.0); a = ap.parse_args()
    img = cv2.imread(a.image) if a.image else fetch(); piezas, diff, mask = detectar_piezas(img, a.thr)
    occ_, det_ = ocupacion_por_casilla(img, a.thr); print('POR CASILLA:'); print('     a  b  c  d  e  f  g  h'); [print(f'  {r}  ' + '  '.join((occ_[f'{c}{r}'] or '.') for c in 'abcdefgh')) for r in range(8, 0, -1)]; print('  dudosas (fraccion 0.25-0.65):', {k: v for k, v in det_.items() if 0.25 <= v[0] <= 0.65})
    grid = {f"{f}{r}": "." for f in "abcdefgh" for r in range(1, 9)}
    for p in piezas: grid[p["casilla"]] = "B" if p["color"] == "blanca" else "N"
    print("     " + "  ".join("abcdefgh"))
    for r in range(8, 0, -1): print(f"  {r}  " + "  ".join(grid[f"{f}{r}"] for f in "abcdefgh"))
    for p in piezas: print(f"  {p['casilla']}: {p['color']} (luminosidad {p['luminosidad']:.0f}, area {p['area']} px, centro {np.round(p['centro_px'])})")
    if not piezas: print("  (tablero vacio)")
    if a.guardar:
        o = img.copy(); o[mask > 0] = (0.5 * o[mask > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8); cv2.imwrite(a.guardar, cv2.resize(o, (1280, 720)))
