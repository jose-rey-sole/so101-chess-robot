#!/usr/bin/env python3
"""Dataset YOLO de la vista NUEVA (oblicua) con CAJAS 3D: cada pieza se proyecta como cilindro con su altura real (pieces_info.json), usando la pose de la camara por PnP
(esquinas del lattice calibrado con el tablero vacio + intrinsecos de la camara fija). Etiquetas = FEN de cada foto (registro.jsonl de capturar_partida.py).
Orientacion medida: rangos a lo largo del eje horizontal (8 izq .. 1 der), columnas a..h de ABAJO a ARRIBA.  Papel: 284 x 240.5 mm -> casilla 35.5 (columnas) x 30.06 (rangos) mm.
  python vision_yolo/build_dataset_real.py --sesion partidas/20261201_232200 --val_luz tenue [--aug 8] [--preview 6]
  --val_luz tenue  -> entrena con las demas luces y valida con la tenue (prueba de robustez);  --val_luz '' -> todo a entrenar (la validacion repite las fotos tenues solo para vigilar)."""
import sys, json, argparse, shutil
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent; PROY = ROOT.parent; REAL = ROOT / "real_nueva"; OUT = ROOT / "dataset_real"
sys.path.insert(0, str(ROOT))
from aumentos import aumentar, CLASES
DX, DY = 240.477 / 8, 284.009 / 8                      # mm por casilla: DX a lo largo del eje horizontal de la imagen (rangos), DY a lo largo del vertical (columnas a..h)
ALTO = {k: v["height_m"] * 1000 for k, v in json.loads((PROY.parent / "hardware/model/pieces_info.json").read_text()).items()}
NOMBRE = dict(P="pawn", N="knight", B="bishop", R="rook", Q="queen", K="king")
R_BASE = 12.0; R_TOP = dict(P=6.5, N=9.0, B=6.5, R=11.0, Q=8.5, K=8.5)      # radios aproximados (mm) de la base y de la cabeza

SESION_BASE = "20261201_232200"                       # la sesion calibrada con real_nueva/lattice_nueva.npy; cualquier otra necesita su propio lattice_sesion.npy (la camara se mueve entre sesiones)

def camara(lattice=None):
    fs = cv2.FileStorage(str(PROY.parent / "calibration/intrinsics_global.yaml"), cv2.FILE_STORAGE_READ); K, D = fs.getNode("K").mat(), fs.getNode("D").mat(); fs.release()
    L = np.load(lattice or REAL / "lattice_nueva.npy").astype(np.float64)                        # (7,7,2): fila i desde arriba, columna j desde la izquierda
    obj = np.array([[(j + 1) * DX, (i + 1) * DY, 0.0] for i in range(7) for j in range(7)]); ok, rv, tv = cv2.solvePnP(obj, L.reshape(-1, 2), K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    pr, _ = cv2.projectPoints(obj, rv, tv, K, D); err = float(np.linalg.norm(pr.reshape(-1, 2) - L.reshape(-1, 2), axis=1).mean()); return K, D, rv, tv, err

def fen_map(fen):
    m = {}
    for i, row in enumerate(fen.split()[0].split("/")):
        f = 0
        for ch in row:
            if ch.isdigit(): f += int(ch)
            else: m[f"{'abcdefgh'[f]}{8 - i}"] = ch; f += 1
    return m

def caja(K, D, rv, tv, sq, ch, shape):
    """caja 2D (x0,y0,x1,y1) de la pieza en la casilla sq: cilindro base z=0 -> cabeza z=-altura (z negativo = hacia la camara)"""
    f = "abcdefgh".index(sq[0]); r = 7 - f; c = 8 - int(sq[1]); cx, cy = (c + 0.5) * DX, (r + 0.5) * DY; t = ch.upper(); h = ALTO[NOMBRE[t]]
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False); pts = np.array([[cx + R_BASE * np.cos(x), cy + R_BASE * np.sin(x), 0.0] for x in a] + [[cx + R_TOP[t] * np.cos(x), cy + R_TOP[t] * np.sin(x), -h] for x in a])
    p, _ = cv2.projectPoints(pts, rv, tv, K, D); p = p.reshape(-1, 2); H, W = shape[:2]; x0, y0 = np.maximum(p.min(0), 0); x1, y1 = np.minimum(p.max(0), [W, H]); return x0, y0, x1, y1

def etiquetas(fen, K, D, rv, tv, shape):
    H, W = shape[:2]; L = []
    for sq, ch in fen_map(fen).items():
        x0, y0, x1, y1 = caja(K, D, rv, tv, sq, ch, shape)
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        L.append((CLASES.index(("w" if ch.isupper() else "b") + ch.upper()), (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H, sq))
    return L

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sesion", type=Path, nargs="+", required=True)
    ap.add_argument("--sesion_prueba", type=Path, nargs="+", default=[],
                    help="sesiones independientes reservadas para evaluación")
    ap.add_argument("--salida", type=Path, help="carpeta nueva para conservar los datasets anteriores")
    ap.add_argument("--val_luz", default="tenue")
    ap.add_argument("--aug", type=int, default=8)
    ap.add_argument("--preview", type=int, default=0)
    a = ap.parse_args()

    def ruta(sesion):
        return (sesion if sesion.exists() else REAL / sesion).resolve()

    entrenamiento = [ruta(s) for s in a.sesion]
    prueba = [ruta(s) for s in a.sesion_prueba]
    sesiones = entrenamiento + prueba
    if len({s.name for s in sesiones}) != len(sesiones):
        ap.error("cada sesión debe tener un nombre único y pertenecer a un solo grupo")
    for ses in sesiones:
        if not (ses / "registro.jsonl").is_file():
            ap.error(f"falta el registro de {ses}")
        lat = ses / "lattice_sesion.npy"
        if ses.name != SESION_BASE and not lat.is_file():
            ap.error(f"falta {lat}; guarda la retícula de esa sesión")
    out = a.salida.resolve() if a.salida else OUT
    if out.exists():
        if a.salida:
            ap.error(f"la salida ya existe: {out}")
        shutil.rmtree(out)
    for sp in (("train", "val", "test") if prueba else ("train", "val")):
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
    rng = np.random.default_rng(0); n = dict(train=0, val=0, test=0, aug=0, inestables=0, vacias=0); meta = {}; prev = 0
    for ses in sesiones:
        latp = ses / "lattice_sesion.npy"; K, D, rv, tv, err = camara(latp if latp.exists() else None); print(f"{ses.name}: PnP, error de reproyeccion medio de las 49 esquinas = {err:.2f} px ({'calibracion propia' if latp.exists() else 'calibracion base'})")
        for l in (json.loads(x) for x in (ses / "registro.jsonl").read_text().splitlines()):
            if not l["estable"]: n["inestables"] += 1; continue
            img = cv2.imread(str(ses / l["foto"])); Lb = etiquetas(l["fen"], K, D, rv, tv, img.shape); nm = f"{ses.name}_{Path(l['foto']).stem}"
            sps = ["val"] if (a.val_luz and l["luz"] == a.val_luz) else (["train"] + (["val"] if (not a.val_luz and l["luz"] == "tenue") else []))
            if ses in prueba:
                sps = ["test"]
            for sp in sps:
                cv2.imwrite(str(out / "images" / sp / f"{nm}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95]); (out / "labels" / sp / f"{nm}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h, _ in Lb)); n[sp] += 1
                meta[f"{nm}.jpg"] = dict(split=sp, fen=l["fen"], luz=l["luz"], cajas=[dict(cls=c, sq=s, xywhn=[x, y, w, h]) for c, x, y, w, h, s in Lb])
            if "train" in sps:
                for k in range(a.aug):
                    cv2.imwrite(str(out / "images/train" / f"{nm}_aug{k}.jpg"), aumentar(img, rng), [cv2.IMWRITE_JPEG_QUALITY, 92]); shutil.copy(out / "labels/train" / f"{nm}.txt", out / "labels/train" / f"{nm}_aug{k}.txt"); n["aug"] += 1
            if prev < a.preview:
                v = img.copy()
                for c, x, y, w, h, s in Lb:
                    X, Y, W_, H_ = x * img.shape[1], y * img.shape[0], w * img.shape[1], h * img.shape[0]; cv2.rectangle(v, (int(X - W_ / 2), int(Y - H_ / 2)), (int(X + W_ / 2), int(Y + H_ / 2)), (0, 0, 255), 2); cv2.putText(v, f"{CLASES[c]}", (int(X - W_ / 2), int(Y - H_ / 2) - 4), 0, 0.8, (0, 255, 255), 2)
                (out / "preview").mkdir(exist_ok=True); cv2.imwrite(str(out / "preview" / f"{nm}.jpg"), v); prev += 1
    vacios = [s / "vacio_sesion.jpg" for s in entrenamiento if (s / "vacio_sesion.jpg").is_file()]
    if any(s.name == SESION_BASE for s in entrenamiento):
        vacios.insert(0, REAL / "00_vacio.jpg")
    for v_i, vp in enumerate(vacios):
        vac = cv2.imread(str(vp))
        for k in range(4):
            im = vac if k == 0 else aumentar(vac, rng); cv2.imwrite(str(out / "images/train" / f"vacio{v_i}_{k}.jpg"), im); (out / "labels/train" / f"vacio{v_i}_{k}.txt").write_text(""); n["vacias"] += 1
    for ses in prueba:
        vacio = ses / "vacio_sesion.jpg"
        if vacio.is_file():
            nombre = f"{ses.name}_vacio.jpg"
            shutil.copyfile(vacio, out / "images/test" / nombre)
            (out / "labels/test" / f"{Path(nombre).stem}.txt").write_text("")
            meta[nombre] = dict(split="test", fen=None, luz="vacio", cajas=[])
            n["test"] += 1
    test = "test: images/test\n" if prueba else ""
    (out / "meta.json").write_text(json.dumps(meta))
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\n{test}names:\n"
                                  + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASES)))
    print(n)

if __name__ == "__main__": main()
