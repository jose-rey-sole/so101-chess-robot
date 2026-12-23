#!/usr/bin/env python3
"""REVISION de cada jugada del robot (la usa jugar.py --revisar): como agarro (centrado lateral, contacto, sujecion), donde quedo la pieza (camara fija), si movio vecinas y el comentario del usuario.
  ./py.sh control/revision.py reports/partidas/<fecha>          # resumen: promedios y errores repetidos
Signos de la posicion: lado + = hacia la columna h (derecha en la imagen); fondo + = hacia las blancas (abajo en la imagen). Precision de la camara fija: 1-2 mm."""
import json, re, sys
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "camera_calib"))
from verificar_fija import centers
LAT = ROOT / "reports/phase5_handeye/lattice_fija_px.npy"; CLOG = ROOT / "reports/campana_log.txt"
MM_COL, MM_FILA = 33.0, 28.0          # paso del tablero de papel


def _geo():
    C, Hh = centers(np.load(LAT)); return C, np.linalg.inv(Hh)


def _mm(Hi, p):
    w = Hi @ np.array([p[0], p[1], 1.0]); w = w[:2] / w[2]; return np.array([w[0] * MM_COL, w[1] * MM_FILA])


def base_pieza(img, sq):
    """centro del disco de la base de la pieza en la casilla sq: circulo que mejor sigue los bordes, usando el arco del lado hacia el centro de la imagen (el cuerpo tapa el otro).
    -> dict(lado_mm, fondo_mm, calidad) respecto al centro de la casilla, o None"""
    C, Hi = _geo(); c0 = np.array(C[(sq[0], int(sq[1]))]); g = cv2.GaussianBlur(img, (0, 0), 1.2).astype(np.float32)
    gx = np.stack([cv2.Sobel(g[..., k], cv2.CV_32F, 1, 0) for k in range(3)]); gy = np.stack([cv2.Sobel(g[..., k], cv2.CV_32F, 0, 1) for k in range(3)])
    nadir = np.array([img.shape[1] / 2, img.shape[0] / 2]); v = nadir - c0; a0 = np.arctan2(v[1], v[0])
    ang = a0 + np.linspace(-np.radians(100), np.radians(100), 60); nx, ny = np.cos(ang), np.sin(ang)
    lado_px = np.linalg.norm(np.array(C[("e", int(sq[1]))]) - np.array(C[("d", int(sq[1]))]))
    best = None
    for R in np.arange(0.35, 0.42, 0.0075) * lado_px:
        dx, dy = np.meshgrid(np.arange(-30, 31), np.arange(-30, 31)); cx = (c0[0] + dx)[..., None]; cy = (c0[1] + dy)[..., None]
        X = np.clip(np.round(cx + R * nx).astype(int), 0, img.shape[1] - 1); Y = np.clip(np.round(cy + R * ny).astype(int), 0, img.shape[0] - 1)
        e = np.max([np.abs(gx[k][Y, X] * nx + gy[k][Y, X] * ny) for k in range(3)], axis=0)
        sc = np.mean(np.minimum(e, 250.0), axis=-1) * (1 - 0.0025 * np.hypot(dx, dy))          # saturado (que no gane un borde muy fuerte) y leve preferencia por lo cercano al centro
        i = np.unravel_index(np.argmax(sc), sc.shape)
        if best is None or sc[i] > best[0]: best = (float(sc[i]), c0 + [dx[i], dy[i]], float(R), float((e[i] > 60).mean()))
    d = _mm(Hi, best[1]) - _mm(Hi, c0)
    return dict(lado_mm=round(float(d[0]), 1), fondo_mm=round(float(d[1]), 1), calidad=round(best[3], 2), px=[float(best[1][0]), float(best[1][1])], r=best[2])


def vecinas_movidas(antes, despues, casillas, min_mm=1.2):
    """desplazamiento (mm) de las piezas que NO debian moverse, comparando su recorte antes/despues. -> {casilla: mm}"""
    C, Hi = _geo(); a = cv2.cvtColor(antes, cv2.COLOR_BGR2GRAY); b = cv2.cvtColor(despues, cv2.COLOR_BGR2GRAY); out = {}
    for sq in casillas:
        c = np.array(C[(sq[0], int(sq[1]))]).astype(int); h, s = 42, 18
        x0, y0 = c - h; t = a[max(y0, 0):c[1] + h, max(x0, 0):c[0] + h]; X0, Y0 = max(x0 - s, 0), max(y0 - s, 0); reg = b[Y0:c[1] + h + s, X0:c[0] + h + s]
        if t.shape[0] > reg.shape[0] or t.shape[1] > reg.shape[1]: continue
        m = cv2.matchTemplate(reg, t, cv2.TM_CCOEFF_NORMED); _, q, _, p = cv2.minMaxLoc(m)
        shift = np.array([p[0] + X0 - max(x0, 0), p[1] + Y0 - max(y0, 0)], float)
        mm = float(np.linalg.norm(_mm(Hi, c + shift) - _mm(Hi, c)))
        if q < 0.6: out[sq] = "cambio mucho (¿caida o girada?)"
        elif mm >= min_mm: out[sq] = round(mm, 1)
    return out


def tam_log(): return CLOG.stat().st_size if CLOG.exists() else 0


def leer_log(desde):
    """datos del agarre en lo que campana.py escribio a partir de la posicion 'desde' (solo la ejecucion real, --go)"""
    if not CLOG.exists(): return {}
    with open(CLOG, "rb") as f: f.seek(desde); txt = f.read().decode(errors="replace")
    reales = [b for b in txt.split("\n$ pick_place_real ") if " --go" in b.split("\n")[0]]
    if not reales: return {}
    b = reales[-1]; r = {}
    m = re.search(r"CENTRADO: pieza a ([+-][\d.]+) mm", b); r["centrado_mm"] = float(m.group(1)) if m else None
    ajuste = re.search(r"ajuste estimado ([\d.]+) mm", b)
    residual = re.search(r"(?:residual visual medido|restante estimado hacia el objetivo) ([\d.]+) mm", b)
    if ajuste and residual and "Continúo hacia el centro calibrado" not in b:
        r["correccion_camara_mm"] = float(ajuste[1])
        r["residual_agarre_mm"] = float(residual[1])
    if "CENTRADO: no pude" in b or "medida dudosa" in b: r["centrado_nota"] = "no corregido"
    m = re.search(r"PUERTA de contacto: gripper en raw (\d+) \(apertura ~([\d.]+) mm.*?: (HAY PIEZA|LLEGO AL LIMITE)", b)
    if m: r["contacto_mm"] = float(m.group(2)); r["agarro"] = m.group(3) == "HAY PIEZA"
    s = re.findall(r"SUJECION tras '([^']+)': corriente (\d+) mA \(referencia (\d+) mA\), raw (\d+)", b)
    if s: r["sujecion"] = [dict(etapa=e, mA=int(i), ref=int(j), raw=int(k)) for e, i, j, k in s]
    r["completo"] = "ETAPAS COMPLETADAS" in b
    return r


def revisar(antes, despues, pasos, logs, occupied):
    """pasos = [(origen, destino, tipo, es_negra)], logs = dict por paso, occupied = casillas con pieza ANTES de la jugada. -> (registro, lineas de texto)"""
    reg = dict(pasos=[]); txt = []; tocadas = {q for s, d, *_ in pasos for q in (s, d)}
    for (src, dst, tipo, negra), L in zip(pasos, logs + [{}] * len(pasos)):
        p = dict(origen=src, destino=dst, pieza=tipo, negra=bool(negra), **L)
        t = f"{tipo} {src}->{dst}: "
        t += "agarro" if L.get("agarro") else ("NO agarro nada" if "agarro" in L else "sin dato de agarre")
        if L.get("centrado_mm") is not None: t += f", corrigio de lado {L['centrado_mm']:+.1f} mm"
        elif negra: t += ", SIN centrado con la camara"
        antes_p = base_pieza(antes, src) if not src.startswith("D:") else None
        if antes_p: p["inicio"] = antes_p; t += f" | estaba (lado {antes_p['lado_mm']:+.1f}, fondo {antes_p['fondo_mm']:+.1f})"
        if not dst.startswith("D:"):
            f = base_pieza(despues, dst); p["final"] = f
            t += f" | quedo (lado {f['lado_mm']:+.1f}, fondo {f['fondo_mm']:+.1f}) mm" + ("  [medida dudosa]" if f["calidad"] < 0.75 else "")
        reg["pasos"].append(p); txt.append(t)
    mov = vecinas_movidas(antes, despues, sorted(set(occupied) - tocadas)); reg["vecinas_movidas"] = mov
    txt.append("vecinas movidas: " + (", ".join(f"{k} ({v if isinstance(v, str) else str(v) + ' mm'})" for k, v in mov.items()) if mov else "ninguna"))
    return reg, txt


def resumen(carpeta):
    f = Path(carpeta) / "revision.jsonl"
    if not f.exists(): return ["(sin jugadas revisadas)"]
    J = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]; P = [p for j in J for p in j["pasos"]]; out = [f"jugadas del robot revisadas: {len(J)} | agarres: {len(P)} | fallos: {sum(j['resultado'] != 'robot ok' for j in J)}"]
    def stat(v): v = np.array(v, float); return f"media {v.mean():+.1f}, |media| {np.abs(v).mean():.1f}, max {np.abs(v).max():.1f} (n={len(v)})"
    fin = [p["final"] for p in P if p.get("final") and p["final"]["calidad"] >= 0.75]
    if fin: out += ["posicion final, lado: " + stat([x["lado_mm"] for x in fin]), "posicion final, fondo: " + stat([x["fondo_mm"] for x in fin])]
    par = [(p["inicio"], p["final"]) for p in P if p.get("inicio") and p.get("final") and min(p["inicio"]["calidad"], p["final"]["calidad"]) >= 0.75]
    if par: out += ["cambio fin - inicio, fondo (error propio del robot hacia delante/atras): " + stat([b["fondo_mm"] - a["fondo_mm"] for a, b in par])]
    c = [p["centrado_mm"] for p in P if p.get("centrado_mm") is not None]
    if c: out.append("correccion lateral de la camara: " + stat(c))
    for tipo in sorted({p["pieza"] for p in P}):
        q = [p for p in P if p["pieza"] == tipo]; ff = [p["final"] for p in q if p.get("final") and p["final"]["calidad"] >= 0.75]
        out.append(f"  {tipo:7s} n={len(q)} sin agarre={sum(p.get('agarro') is False for p in q)}" + (f" | final |lado| {np.mean([abs(x['lado_mm']) for x in ff]):.1f} |fondo| {np.mean([abs(x['fondo_mm']) for x in ff]):.1f} mm" if ff else ""))
    mv = [(j["turno"], k, v) for j in J for k, v in j.get("vecinas_movidas", {}).items()]
    out.append(f"vecinas movidas: {len(mv)}" + "".join(f"\n  turno {t}: {k} {v}" for t, k, v in mv))
    com = [(j["turno"], j["jugada"], j["comentario"]) for j in J if j.get("comentario")]
    out.append(f"comentarios: {len(com)}" + "".join(f"\n  turno {t} ({s}): {c}" for t, s, c in com))
    return out


def datos_visor(carpetas):
    registros = []
    for carpeta in carpetas:
        try:
            for linea in (Path(carpeta) / "revision.jsonl").read_text().splitlines():
                try:
                    registros.append(json.loads(linea))
                except ValueError:
                    continue
        except OSError:
            continue
    pasos = [paso for jugada in registros for paso in jugada.get("pasos", [])]
    fines = [p["final"] for p in pasos if p.get("final") and p["final"].get("calidad", 0) >= .75]

    def estadistica(valores):
        valores = [abs(v) for v in valores if v is not None]
        return {"medio": sum(valores) / len(valores), "maximo": max(valores)} if valores else None

    final = None
    if fines:
        final = dict(lado=sum(f["lado_mm"] for f in fines) / len(fines),
                     fondo=sum(f["fondo_mm"] for f in fines) / len(fines))
    return dict(jugadas=len(registros), piezas=len(pasos),
                fallos=sum(j.get("resultado") == "FALLO" for j in registros),
                vecinas=sum(len(j.get("vecinas_movidas", {})) for j in registros), final=final,
                lado=estadistica(f["lado_mm"] for f in fines), fondo=estadistica(f["fondo_mm"] for f in fines),
                correccion=estadistica(p.get("correccion_camara_mm", p.get("centrado_mm")) for p in pasos),
                comentarios=[j["comentario"] for j in registros if j.get("comentario")])


if __name__ == "__main__": print("\n".join(resumen(sys.argv[1])))
