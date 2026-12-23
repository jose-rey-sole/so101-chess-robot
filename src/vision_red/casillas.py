#!/usr/bin/env python3
"""Clasificador por casilla (vacia / blanca / negra) con tus fotos etiquetadas. Evalua dejando FUERA una sesion entera.
  python -I src/vision_red/casillas.py          (usa la GPU; no toca camaras ni robot)"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
PROY = Path(__file__).resolve().parents[1]
VY = PROY / "vision_yolo"
TAM, MARGEN = 64, 14                       # recorte de 64 px: la casilla ocupa el centro y se ve ~40 % de las vecinas
NOMBRES = [f + str(r) for r in range(8, 0, -1) for f in "abcdefgh"]          # orden fijo de las 64 casillas


def etiquetas_de_fen(fen):
    """0 vacia, 1 blanca, 2 negra, en el orden de NOMBRES."""
    y = []
    for fila in fen.split()[0].split("/"):
        for c in fila:
            y += [0] * int(c) if c.isdigit() else [1 if c.isupper() else 2]
    return np.array(y)


def recortes(img, quads):
    destino = np.float32([[MARGEN, MARGEN], [TAM - MARGEN, MARGEN], [TAM - MARGEN, TAM - MARGEN], [MARGEN, TAM - MARGEN]])
    out = []
    for n in NOMBRES:
        q = np.float32(quads[n]); c = q.mean(0)
        q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]          # arriba-izq, arriba-der, abajo-der, abajo-izq EN LA IMAGEN
        H = cv2.getPerspectiveTransform(q, destino)
        out.append(cv2.warpPerspective(img, H, (TAM, TAM), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(out)


def quads_de_reticula(lat):
    """Reticula 7x7 de esquinas interiores (fila desde arriba, columna desde la izquierda) de las sesiones oblicuas."""
    j, i = np.meshgrid(np.arange(1, 8), np.arange(1, 8))
    H, _ = cv2.findHomography(np.c_[j.ravel(), i.ravel()].astype(float), lat.reshape(-1, 2).astype(float))
    q = {}
    for k in range(8):
        for c in range(8):
            pts = np.array([[[c, k], [c + 1, k], [c + 1, k + 1], [c, k + 1]]], float)
            q[f"{'abcdefgh'[7 - k]}{8 - c}"] = cv2.perspectiveTransform(pts, H)[0]
    return q


def cargar():
    """-> lista de fotos: dict(dominio, grupo, ruta, quads, fen)."""
    fotos = []
    meta = json.loads((VY / "dataset/meta.json").read_text())                  # partidas con vista cenital (27-nov)
    for nombre, m in meta.items():
        ruta = VY / "dataset/images" / m["split"] / nombre
        if ruta.exists():
            fotos.append(dict(dominio="cenital", grupo=m["split"], ruta=ruta, quads=m["quads"], fen=m["fen"], nombre=nombre))
    for ses, lat in (("20261201_232200", VY / "real_nueva/lattice_nueva.npy"), ("20261201_235902", None)):
        carpeta = VY / "real_nueva/partidas" / ses
        quads = quads_de_reticula(np.load(lat if lat else carpeta / "lattice_sesion.npy"))
        for linea in (carpeta / "registro.jsonl").read_text().splitlines():
            r = json.loads(linea)
            if r.get("estable", True) and (carpeta / r["foto"]).exists():
                fotos.append(dict(dominio=ses, grupo=r.get("luz", ""), ruta=carpeta / r["foto"], quads=quads, fen=r["fen"], nombre=r["foto"], ply=r.get("ply")))
    for f in fotos:
        img = cv2.imread(str(f["ruta"]))
        f["x"] = recortes(img, f["quads"])
        f["y"] = etiquetas_de_fen(f["fen"])
    return fotos


class Red(nn.Module):
    def __init__(self):
        super().__init__()
        capas, c = [], 3
        for s in (32, 64, 128, 128):
            capas += [nn.Conv2d(c, s, 3, padding=1), nn.BatchNorm2d(s), nn.SiLU(), nn.Conv2d(s, s, 3, padding=1), nn.BatchNorm2d(s), nn.SiLU(), nn.MaxPool2d(2)]
            c = s
        self.base = nn.Sequential(*capas)
        self.fin = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 4, 128), nn.SiLU(), nn.Linear(128, 3))

    def forward(self, x):
        return self.fin(self.base(x))


def aumentar(x):
    """Luz, color, desenfoque, ruido, giro/escala/desplazamiento: lo que cambia entre dias y montajes."""
    n, dev = len(x), x.device
    ang = (torch.rand(n, device=dev) - 0.5) * 0.35 + torch.randint(0, 4, (n,), device=dev) * (np.pi / 2)
    esc = 1 + (torch.rand(n, device=dev) - 0.5) * 0.35
    espejo = torch.randint(0, 2, (n,), device=dev) * 2 - 1
    T = torch.zeros(n, 2, 3, device=dev)
    T[:, 0, 0] = torch.cos(ang) * esc * espejo; T[:, 0, 1] = -torch.sin(ang) * esc
    T[:, 1, 0] = torch.sin(ang) * esc * espejo; T[:, 1, 1] = torch.cos(ang) * esc
    T[:, :, 2] = (torch.rand(n, 2, device=dev) - 0.5) * 0.16
    x = F.grid_sample(x, F.affine_grid(T, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    x = x.clamp(1e-3, 1) ** torch.exp((torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 1.1)           # gamma
    x = x * torch.exp((torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 1.0)                           # exposicion
    x = x * torch.exp((torch.rand(n, 3, 1, 1, device=dev) - 0.5) * 0.45)                          # color de la luz
    gris = x.mean(1, keepdim=True)
    x = gris + (x - gris) * (0.5 + torch.rand(n, 1, 1, 1, device=dev))                            # saturacion
    m = torch.rand(n, device=dev) < 0.3
    if m.any():
        x[m] = F.avg_pool2d(x[m], 3, 1, 1)
    return (x + torch.randn_like(x) * 0.03 * torch.rand(n, 1, 1, 1, device=dev)).clamp(0, 1)


def tensor(fotos, dev):
    X = torch.from_numpy(np.concatenate([f["x"] for f in fotos])).permute(0, 3, 1, 2).float().div(255)
    y = torch.from_numpy(np.concatenate([f["y"] for f in fotos])).long()
    return X.to(dev), y.to(dev)


def entrenar(fotos, epocas=40, semilla=0):
    torch.manual_seed(semilla)
    dev = "cuda"
    X, y = tensor(fotos, dev)
    red = Red().to(dev)
    opt = torch.optim.AdamW(red.parameters(), 2e-3, weight_decay=0.05)
    lote = 256
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epocas * (len(X) // lote + 1))
    peso = (len(y) / (3 * torch.bincount(y, minlength=3).float())).sqrt()
    red.train()
    for _ in range(epocas):
        for idx in torch.randperm(len(X), device=dev).split(lote):
            perdida = F.cross_entropy(red(aumentar(X[idx])), y[idx], weight=peso, label_smoothing=0.03)
            opt.zero_grad(); perdida.backward(); opt.step(); plan.step()
    return red.eval()


@torch.no_grad()
def probar(red, fotos):
    """probabilidades (fotos, 64, 3), promediando 4 giros."""
    X, _ = tensor(fotos, "cuda")
    p = sum(red(torch.rot90(X, k, (2, 3))).softmax(1) for k in range(4)) / 4
    return p.cpu().numpy().reshape(len(fotos), 64, 3)


def informe(nombre, pred, fotos):
    y = np.stack([f["y"] for f in fotos])
    mal = pred != y
    ocup = (pred > 0) != (y > 0)
    print(f"  {nombre:34s} casillas bien {100 * (1 - mal.mean()):6.2f} % | ocupacion {100 * (1 - ocup.mean()):6.2f} % | fotos con las 64 bien {100 * (mal.sum(1) == 0).mean():5.1f} % | errores por foto {mal.sum(1).mean():5.2f}")


def main():
    fotos = cargar()
    de = lambda f: [x for x in fotos if f(x)]
    cen, obl1, obl2 = de(lambda x: x["dominio"] == "cenital"), de(lambda x: x["dominio"] == "20261201_232200"), de(lambda x: x["dominio"] == "20261201_235902")
    print(f"fotos: cenital {len(cen)}, oblicua A {len(obl1)}, oblicua B {len(obl2)}  ->  {64 * len(fotos)} casillas\n")
    pruebas = {"oblicua A (no vista)": (cen + obl2, obl1), "oblicua B (no vista)": (cen + obl1, obl2),
               "partidas cenitales no vistas": (de(lambda x: not (x["dominio"] == "cenital" and x["grupo"] == "val")), de(lambda x: x["dominio"] == "cenital" and x["grupo"] == "val")),
               "OTRA VISTA: toda la cenital": (obl1 + obl2, cen)}
    salida = {}
    for nombre, (tr, te) in pruebas.items():
        red = entrenar(tr)
        p = probar(red, te)
        print(f"{nombre}: entrenada con {len(tr)} fotos, examinada con {len(te)}")
        informe("red por casilla", p.argmax(2), te)
        salida[nombre] = dict(prob=p, y=np.stack([f["y"] for f in te]), fen=[f["fen"] for f in te], nombre=[f["nombre"] for f in te], dominio=[f["dominio"] for f in te], ruta=[str(f["ruta"]) for f in te])
    np.savez_compressed(AQUI / "resultados.npz", **{f"{k}|{c}": np.array(v) for k, d in salida.items() for c, v in d.items()})
    torch.save(entrenar(fotos, epocas=45).state_dict(), AQUI / "red_casillas.pt")
    print("\nmodelo final (todas las fotos): red_casillas.pt")


if __name__ == "__main__":
    main()
