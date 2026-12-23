#!/usr/bin/env python3
"""Evalua un modelo en fotos de la vista nueva con posicion conocida (dataset_real/meta.json): empareja cada pieza REAL con la deteccion de mayor IoU (>= --iou) y cuenta
aciertos (tipo+color), tipo/color errado, piezas NO vistas y detecciones SOBRANTES (fantasmas). Es la medida honesta: pieza a pieza, no mAP.
  python -I vision_yolo/evaluar_real.py runs/real_v1/weights/best.pt [--split val] [--conf 0.25] [--iou 0.3] [--comparar runs/base/weights/best.pt]"""
import sys, json, argparse
from collections import Counter
from pathlib import Path
import numpy as np, cv2
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parent; CL = [f"{c}{p}" for c in "wb" for p in "PNBRQK"]

def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x1 - x0) * max(0, y1 - y0); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i; return i / u if u > 0 else 0

def evaluar(pesos, imgs, meta, conf, thr, imgsz, verbose=False):
    m = YOLO(str(pesos)); tot = Counter(); conf_pairs = Counter(); por_luz = {}; por_tipo = {}
    for p in imgs:
        mt = meta[p.name]; img = cv2.imread(str(p)); H, W = img.shape[:2]
        gt = [(CL[c["cls"]], [(c["xywhn"][0] - c["xywhn"][2] / 2) * W, (c["xywhn"][1] - c["xywhn"][3] / 2) * H, (c["xywhn"][0] + c["xywhn"][2] / 2) * W, (c["xywhn"][1] + c["xywhn"][3] / 2) * H]) for c in mt["cajas"]]
        r = m.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]; pr = [(CL[int(b.cls)], b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes]
        pares = sorted(((iou(g[1], q[1]), i, j) for i, g in enumerate(gt) for j, q in enumerate(pr)), reverse=True); ug, uq = set(), set(); luz = por_luz.setdefault(mt["luz"], Counter())
        for v, i, j in pares:
            if v < thr: break
            if i in ug or j in uq: continue
            ug.add(i); uq.add(j); g, q = gt[i][0], pr[j][0]; ok = g == q; tt = por_tipo.setdefault(g, Counter()); tt["n"] += 1; tt["ok"] += ok
            if ok: tot["bien"] += 1; luz["bien"] += 1
            elif g[0] != q[0]: tot["color_mal"] += 1; luz["color_mal"] += 1; conf_pairs[(g, q)] += 1
            else: tot["tipo_mal"] += 1; luz["tipo_mal"] += 1; conf_pairs[(g, q)] += 1
        for i, g in enumerate(gt):
            if i not in ug: tot["no_vista"] += 1; luz["no_vista"] += 1; por_tipo.setdefault(g[0], Counter())["n"] += 1
        tot["fantasmas"] += len(pr) - len(uq); luz["fantasmas"] += len(pr) - len(uq); tot["piezas"] += len(gt); luz["piezas"] += len(gt); tot["fotos"] += 1; luz["fotos"] += 1
    return tot, por_luz, por_tipo, conf_pairs

def informe(nombre, tot, por_luz, por_tipo, conf_pairs):
    n = tot["piezas"]; print(f"\n=== {nombre} ===\nfotos {tot['fotos']} | piezas reales {n}\n  acierta tipo+color : {tot['bien']:4d}  ({100 * tot['bien'] / max(n, 1):.1f} %)\n  color errado       : {tot['color_mal']:4d}\n  tipo errado        : {tot['tipo_mal']:4d}\n  NO la ve           : {tot['no_vista']:4d}\n  detecciones sobrantes (fantasmas): {tot['fantasmas']}")
    for luz, c in por_luz.items(): print(f"  luz {luz:7s}: {c['bien']}/{c['piezas']} bien ({100 * c['bien'] / max(c['piezas'], 1):.1f} %) | fantasmas {c['fantasmas']}")
    print("  por tipo (aciertos/total):", "  ".join(f"{k} {v['ok']}/{v['n']}" for k, v in sorted(por_tipo.items())))
    if conf_pairs: print("  confusiones mas frecuentes (real->modelo):", ", ".join(f"{a}->{b} x{c}" for (a, b), c in conf_pairs.most_common(6)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("pesos", type=Path); ap.add_argument("--comparar", type=Path); ap.add_argument("--dataset", default="dataset_real"); ap.add_argument("--split", default="val", choices=("val", "train", "test", "todos")); ap.add_argument("--solo", default="", help="solo fotos cuyo nombre contenga este texto (p. ej. una sesion: 235902)")
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--iou", type=float, default=0.3); ap.add_argument("--imgsz", type=int, default=1280); a = ap.parse_args()
    meta = json.loads((ROOT / a.dataset / "meta.json").read_text()); imgs = [ROOT / a.dataset / "images" / v["split"] / k for k, v in sorted(meta.items()) if (a.split == "todos" or v["split"] == a.split) and a.solo in k]
    if not imgs:
        ap.error("el grupo seleccionado no contiene fotos")
    print(f"fotos de '{a.split}'{' ('+a.solo+')' if a.solo else ''}: {len(imgs)} | conf>={a.conf} | emparejado IoU>={a.iou}")
    for pesos in ([a.pesos, a.comparar] if a.comparar else [a.pesos]):
        informe(str(pesos), *evaluar(pesos, imgs, meta, a.conf, a.iou, a.imgsz))
