#!/usr/bin/env python3
"""Centrado lateral con la camara de muneca: localiza la pieza OSCURA entre/bajo los dedos en la vista desde el hover y ajusta  columna = u0 + k * (desfase de la pinza).
  ./py.sh camera_calib/centrado.py reports/centrado/<carpeta> [...]   # detecta, ajusta y dibuja"""
import sys, json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
from localize_platform import load_intrinsics


def detectar(img, color="N", K=None, D=None, pieza=None):
    """-> dict(u, v, area, ancho) de la pieza bajo las puntas de los dedos, en pixeles SIN distorsion; None si no hay una deteccion limpia."""
    if K is None: K, D, _, _ = load_intrinsics("wrist")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); s, v = hsv[..., 1], hsv[..., 2]
    umbral = 75 if pieza == "pawn" else 55          # con luz fuerte el peon sale mas claro; con 75 su centro cambia <= 0.7 px en las fotos antiguas (en piezas altas 75 funde zonas: se deja 55)
    m = ((v < umbral) if color == "N" else ((s < 105) & (v > 125))).astype(np.uint8)
    m[:180 if pieza == "pawn" and color == "N" else 300] = 0; m[:, :300] = 0; m[:, 980:] = 0                                # ventana bajo las puntas de los dedos (imagen 1280x720)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    relleno_min = 0.50 if pieza == "pawn" else 0.55
    cand = [k for k in range(1, n) if st[k, 4] > 5000 and 70 < st[k, 2] < 330 and 70 < st[k, 3] < 360 and st[k, 4] / (st[k, 2] * st[k, 3]) > relleno_min]
    if not cand: return None
    k = min(cand, key=lambda k: abs(cen[k][0] - 600) + 0.3 * abs(cen[k][1] - 450))
    pts = np.column_stack(np.nonzero(lab == k))[:, ::-1].astype(np.float32)[::7]
    und = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    return dict(u=float(und[:, 0].mean()), v=float(und[:, 1].mean()), area=int(st[k, 4]), ancho=int(st[k, 2]), centro_img=[float(cen[k][0]), float(cen[k][1])])


MODELO = ROOT / "reports/centrado/modelo.json"; MODELO_R = ROOT / "reports/centrado/modelo_radial.json"


def desfase_radial(v, z_tcp_mm, d_mm, pieza):
    """desfase DELANTE-ATRAS (mm, + = alejandose de la base) de la pieza respecto al punto de agarre. d_mm = donde esta la pinza respecto a ese punto. None si no esta calibrada."""
    if not MODELO_R.exists(): return None
    M = json.loads(MODELO_R.read_text()).get(pieza)
    if not M or not M.get("activo"): return None
    if len(M["z"]) > 1: z_tcp_mm = float(np.clip(z_tcp_mm, min(M["z"]) - 5, max(M["z"]) + 5)); k = float(np.polyval(np.polyfit(M["z"], M["k"], 1), z_tcp_mm)); v0 = float(np.polyval(np.polyfit(M["z"], M["v0"], 1), z_tcp_mm))
    else: k, v0 = M["k"][0], M["v0"][0]
    return float(d_mm - (v - v0) / k)


def ajustar_radial(carpetas):
    """v = v0(z) + k(z) * (d - e): se ajusta una recta por altura con las vistas desplazadas delante-atras (e = 0: pieza recien soltada). Se activa si el residuo es < 1 mm."""
    Z, K, V0, res, pieza = [], [], [], [], None
    for c in map(Path, carpetas):
        dat = json.loads((c / "datos.json").read_text()); pieza = dat["pieza"]; X, V, z = [], [], []
        for f in dat["vistas"]:
            r = detectar(cv2.imread(str(c / f"{f['foto']}.jpg")), dat["color"], pieza=pieza)
            if r is None: print(f"  {c.name}/{f['foto']}: NO detectada"); continue
            X.append(f["radial_encoders_mm"]); V.append(r["v"]); z.append(f["tcp_mm"][2])
        if len(X) < 3 or np.ptp(X) < 8: raise SystemExit(f"{c.name}: muy pocas fotos validas o poco recorrido")
        k, v0 = np.polyfit(X, V, 1); e = (np.array(V) - (v0 + k * np.array(X))) / k; res += list(e); Z.append(float(np.mean(z))); K.append(float(k)); V0.append(float(v0))
        print(f"  {c.name}: z {np.mean(z):.0f} mm | {k:.2f} px/mm | residuo RMS {np.sqrt(np.mean(e ** 2)):.2f}, max {np.abs(e).max():.2f} mm")
    ok = float(np.max(np.abs(res))) < 1.0; M = json.loads(MODELO_R.read_text()) if MODELO_R.exists() else {}
    M[pieza] = dict(z=Z, k=K, v0=V0, activo=ok, residuo_max_mm=float(np.max(np.abs(res))), carpetas=[Path(x).name for x in carpetas]); MODELO_R.write_text(json.dumps(M, indent=1))
    print(f"{pieza}: " + ("ACTIVADO el centrado delante-atras" if ok else "residuo demasiado alto (>= 1 mm): NO se activa"))


def desfase_pieza(u, z_tcp_mm, d_mm, pieza):
    """desfase lateral (mm) de la pieza respecto al punto de agarre previsto, visto desde el hover. d_mm = donde esta la pinza respecto a ese punto (encoders). None si la pieza no esta calibrada."""
    M = json.loads(MODELO.read_text())
    if pieza not in M["alturas_ref_mm"]: return None
    k = 1.0 / (M["a"] + M["b"] * (z_tcp_mm - M["alturas_ref_mm"][pieza])); u0 = M["c"] + M["m"] * k
    return float(d_mm - (u - u0) / k - M.get("sesgo_mm", {}).get(pieza, 0.0))


def ajustar_pieza(carpeta):
    """anade una pieza al modelo (ya ajustado con el peon) a partir de sus fotos: altura de referencia (escala) y sesgo lateral (desfase 0 = recien soltada)."""
    c = Path(carpeta); dat = json.loads((c / "datos.json").read_text()); pieza = dat["pieza"]; M = json.loads(MODELO.read_text()); X, U, Z = [], [], []
    for f in dat["vistas"]:
        r = detectar(cv2.imread(str(c / f"{f['foto']}.jpg")), dat["color"])
        if r is not None: X.append(f["lateral_encoders_mm"]); U.append(r["u"]); Z.append(f["tcp_mm"][2])
    if len(X) < 4 or np.ptp(X) < 8: raise SystemExit(f"{pieza}: muy pocas fotos validas ({len(X)})")
    k, u0 = np.polyfit(X, U, 1); res = (U - (u0 + k * np.array(X))) / k
    if np.abs(res).max() > 0.8: raise SystemExit(f"{pieza}: ajuste malo (residuo max {np.abs(res).max():.2f} mm): no la anado")
    M["alturas_ref_mm"][pieza] = float(np.mean(Z) - (1.0 / k - M["a"]) / M["b"]); M.setdefault("sesgo_mm", {})[pieza] = 0.0; MODELO.write_text(json.dumps(M, indent=1))
    M["sesgo_mm"][pieza] = float(np.mean([desfase_pieza(u, z, x, pieza) for u, z, x in zip(U, Z, X)])); M.setdefault("carpetas", []).append(c.name); MODELO.write_text(json.dumps(M, indent=1))
    err = [desfase_pieza(u, z, x, pieza) for u, z, x in zip(U, Z, X)]
    print(f"{pieza}: {len(X)} fotos | k {k:.2f} px/mm | altura ref {M['alturas_ref_mm'][pieza]:.1f} mm | sesgo {M['sesgo_mm'][pieza]:+.2f} mm | error RMS {np.sqrt(np.mean(np.square(err))):.2f} mm, max {np.max(np.abs(err)):.2f} mm -> centrado activo para {pieza}")


def ajustar(carpetas):
    """modelo geometrico: 1/k = a + b*z_tcp ; u0 = c + m*k  (k px/mm, u0 columna con desfase 0). Requiere el peon a 2 o mas alturas."""
    K_, Z_, U0 = [], [], []
    for c in map(Path, carpetas):
        dat = json.loads((c / "datos.json").read_text()); X, U, Z = [], [], []
        for f in dat["vistas"]:
            r = detectar(cv2.imread(str(c / f"{f['foto']}.jpg")), dat["color"])
            if r is not None: X.append(f["lateral_encoders_mm"]); U.append(r["u"]); Z.append(f["tcp_mm"][2])
        k, u0 = np.polyfit(X, U, 1); K_.append(k); U0.append(u0); Z_.append(np.mean(Z))
    b, a = np.polyfit(Z_, 1.0 / np.array(K_), 1); m, c0 = np.polyfit(K_, U0, 1)
    MODELO.write_text(json.dumps(dict(a=float(a), b=float(b), c=float(c0), m=float(m), alturas_ref_mm={"pawn": 0.0}, color="N", carpetas=[Path(x).name for x in carpetas]), indent=1))
    errs = []
    for c in map(Path, carpetas):
        for f in json.loads((c / "datos.json").read_text())["vistas"]:
            r = detectar(cv2.imread(str(c / f"{f['foto']}.jpg")), "N"); errs.append(desfase_pieza(r["u"], f["tcp_mm"][2], f["lateral_encoders_mm"], "pawn"))
    print(f"modelo: a={a:.5f} b={b:.6f} c={c0:.1f} m={m:.2f} | error en {len(errs)} fotos: RMS {np.sqrt(np.mean(np.square(errs))):.2f} mm, max {np.max(np.abs(errs)):.2f} mm")


if __name__ == "__main__":
    if sys.argv[1] == "--radial": ajustar_radial(sys.argv[2:]); sys.exit(0)
    if sys.argv[1] == "--ajustar": ajustar(sys.argv[2:]); sys.exit(0)
    if sys.argv[1] == "--pieza": ajustar_pieza(sys.argv[2]); sys.exit(0)
    for c in map(Path, sys.argv[1:]):
        dat = json.loads((c / "datos.json").read_text()); X, U, nom = [], [], []
        for f in dat["vistas"]:
            r = detectar(cv2.imread(str(c / f"{f['foto']}.jpg")), dat["color"])
            if r is None: print(f"  {f['foto']}: NO detectada"); continue
            X.append(f["lateral_encoders_mm"]); U.append(r["u"]); nom.append(f["foto"])
            print(f"  {f['foto']:18s} desfase {f['lateral_encoders_mm']:+5.1f} mm | u {r['u']:7.1f} v {r['v']:6.1f} area {r['area']}")
        X, U = np.array(X), np.array(U); k, u0 = np.polyfit(X, U, 1); res = (U - (u0 + k * X)) / k
        ref = U[nom.index("ref_tras_soltar")] - k * X[nom.index("ref_tras_soltar")] if "ref_tras_soltar" in nom else None
        print(f"{c.name}: k = {k:.2f} px/mm | u0 = {u0:.1f} px (ref tras soltar {ref and round(float(ref),1)}) | residuo RMS {np.sqrt(np.mean(res**2)):.2f} mm, max {np.abs(res).max():.2f} mm")
