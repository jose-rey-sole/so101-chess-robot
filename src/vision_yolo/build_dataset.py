#!/usr/bin/env python3
"""Genera el dataset YOLO (12 clases: blanca/negra x peon,caballo,alfil,torre,dama,rey) de la camara fija a partir de los FEN reconstruidos + el lattice de cada sesion.
Cajas = cuadro de la casilla (homografia del lattice) ampliado; la cabeza de la pieza se sale algo del cuadro por la perspectiva, la caja es consistente: centro = centro de la casilla.
Division POR SESION (nunca fotos de la misma partida en train y val). Aumentos de luz/brillo/reflejos SOLO en train (copias offline).
  python vision_yolo/build_dataset.py [--max_disc 13] [--aug 8] [--preview N]"""
import sys, json, argparse, random, shutil
from pathlib import Path
import numpy as np, cv2, chess
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "camera_calib")); sys.path.insert(0, str(ROOT / "control")); sys.path.insert(0, str(ROOT / "vision_yolo"))
import ocupacion as O
from verificar_fija import centers
from replay_games import replay
CLASES = [f"{c}{p}" for c in "wb" for p in "PNBRQK"]          # wP wN wB wR wQ wK bP ... bK
VAL = {"20261127_124655", "20261127_141902", "20261127_150629"}
OUT = ROOT / "vision_yolo/dataset"

def cuadros(lat_path):
    P = np.load(lat_path); _, H = centers(P); lat = lambda s, t: (lambda w: w[:2] / w[2])(H @ np.array([s, t, 1.0])); q = {}
    for f in range(8):
        for r in range(8): q[f"{'abcdefgh'[f]}{8 - r}"] = np.array([lat(f - 1, r - 1), lat(f, r - 1), lat(f, r), lat(f - 1, r)])
    return q

def etiquetas(fen, q, shape, amp=1.15):
    b = chess.Board(fen); h, w = shape[:2]; L = []
    for sq in chess.SQUARES:
        pc = b.piece_at(sq)
        if pc is None: continue
        quad = q[chess.square_name(sq)]; c = quad.mean(0); x0, y0 = quad.min(0); x1, y1 = quad.max(0); bw, bh = (x1 - x0) * amp, (y1 - y0) * amp
        cls = CLASES.index(("w" if pc.color else "b") + pc.symbol().upper())
        L.append((cls, c[0] / w, c[1] / h, min(bw / w, 1), min(bh / h, 1)))
    return L

def aumentar(img, rng):
    x = img.astype(np.float32) / 255.0
    x = np.clip(x * rng.uniform(0.35, 1.9) * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32), 0, 1) ** rng.uniform(0.6, 1.8)      # brillo, balance de blancos, gamma
    if rng.random() < 0.7:                                                                                      # reflejos: manchas brillantes suaves
        for _ in range(rng.integers(1, 5)):
            cx, cy, s = rng.uniform(0, x.shape[1]), rng.uniform(0, x.shape[0]), rng.uniform(60, 260); yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]]
            x += (rng.uniform(0.15, 0.7) * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))))[..., None]
    if rng.random() < 0.5: x = x * (0.75 + 0.5 * np.linspace(0, 1, x.shape[1])[None, :, None] ** rng.uniform(0.5, 2)) if rng.random() < 0.5 else x * (0.75 + 0.5 * np.linspace(0, 1, x.shape[0])[:, None, None])   # gradiente de luz
    x = np.clip(x + rng.normal(0, rng.uniform(0, 0.03), x.shape), 0, 1)
    if rng.random() < 0.3: x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.8))
    return (x * 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max_disc", type=int, default=13); ap.add_argument("--aug", type=int, default=8); ap.add_argument("--preview", type=int, default=0); a = ap.parse_args()
    val = json.loads((ROOT / "vision_yolo/validacion.json").read_text()); rng = np.random.default_rng(0)
    if OUT.exists(): shutil.rmtree(OUT)
    for sp in ("train", "val"): (OUT / "images" / sp).mkdir(parents=True); (OUT / "labels" / sp).mkdir(parents=True)
    ses = sorted(x for x in (ROOT / "reports/partidas").iterdir() if x.is_dir())
    def lattice_de(s):
        for t in ses[ses.index(s) + 1:]:
            if (t / "lattice_anterior.npy").exists(): return t / "lattice_anterior.npy"
        return ROOT / "reports/phase5_handeye/lattice_fija_px.npy"
    n = dict(train=0, val=0, aug=0, vacias=0, saltadas=0); prev = 0; meta = {}
    for s in ses:
        if not (s / "registro.txt").exists(): continue
        sp = "val" if s.name in VAL else "train"; q = cuadros(lattice_de(s))
        for p, fen, ply, kind in replay(s)[0]:
            key = str(p.relative_to(ROOT)); d = val.get(key, {}).get("discordantes")
            if d is None or len(d) > a.max_disc: n["saltadas"] += 1; continue
            img = cv2.imread(str(p)); L = etiquetas(fen, q, img.shape); nm = f"{s.name}_{p.stem}"
            cv2.imwrite(str(OUT / "images" / sp / f"{nm}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95]); (OUT / "labels" / sp / f"{nm}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in L)); n[sp] += 1
            meta[f"{nm}.jpg"] = dict(split=sp, fen=fen, quads={k: v.tolist() for k, v in q.items()}, disc_detector_actual=len(d))
            if sp == "train":
                for k in range(a.aug):
                    cv2.imwrite(str(OUT / "images" / sp / f"{nm}_aug{k}.jpg"), aumentar(img, rng), [cv2.IMWRITE_JPEG_QUALITY, 92]); shutil.copy(OUT / "labels" / sp / f"{nm}.txt", OUT / "labels" / sp / f"{nm}_aug{k}.txt"); n["aug"] += 1
            if prev < a.preview:
                v = img.copy()
                for c, x, y, w, h in L:
                    X, Y, W, H = x * img.shape[1], y * img.shape[0], w * img.shape[1], h * img.shape[0]; cv2.rectangle(v, (int(X - W / 2), int(Y - H / 2)), (int(X + W / 2), int(Y + H / 2)), (0, 0, 255), 2); cv2.putText(v, CLASES[c], (int(X - 20), int(Y)), 0, 1.0, (0, 255, 255), 2)
                (OUT / "preview").mkdir(exist_ok=True); cv2.imwrite(str(OUT / "preview" / f"{nm}.jpg"), v); prev += 1
        for vac in ("tablero_vacio.png", "vacio_anterior.png"):                                                 # negativos puros (tablero vacio): sin cajas
            if (s / vac).exists() and sp == "train":
                img = cv2.imread(str(s / vac)); nm = f"{s.name}_{vac[:-4]}"; cv2.imwrite(str(OUT / "images/train" / f"{nm}.jpg"), img); (OUT / "labels/train" / f"{nm}.txt").write_text(""); n["vacias"] += 1
                for k in range(2): cv2.imwrite(str(OUT / "images/train" / f"{nm}_aug{k}.jpg"), aumentar(img, rng)); (OUT / "labels/train" / f"{nm}_aug{k}.txt").write_text("")
    (OUT / "meta.json").write_text(json.dumps(meta))
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASES)))
    print(n, "| clases:", CLASES)
if __name__ == "__main__":
    main()
