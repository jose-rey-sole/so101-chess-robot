#!/usr/bin/env python3
"""Red de la camara de muneca: de un recorte, mapa de calor de donde esta la pieza.
  python -I red_muneca.py evaluar      entrena sin un montaje y mide en el (para cada uno)
  python -I red_muneca.py final        entrena con todo -> red_muneca.pt"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
VENTANA, ENTRADA, MAPA = 256, 128, 32          # px de la foto que ve la red, tamano de entrada y del mapa de calor
dev = "cuda"


class Red(nn.Module):
    def __init__(self):
        super().__init__()
        bloque = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.SiLU())
        self.d1, self.d2, self.d3, self.d4 = bloque(3, 24), bloque(24, 48), bloque(48, 96), bloque(96, 128)
        self.u3, self.u2 = bloque(128 + 96, 96), bloque(96 + 48, 64)
        self.fin = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        a = self.d1(x); b = self.d2(F.max_pool2d(a, 2)); c = self.d3(F.max_pool2d(b, 2)); d = self.d4(F.max_pool2d(c, 2))
        c = self.u3(torch.cat([F.interpolate(d, scale_factor=2), c], 1))
        b = self.u2(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        return self.fin(F.max_pool2d(b, 2))[:, 0]                       # (n, 32, 32)


def recortar(X, centro, ang, esc, espejo):
    """Recortes VENTANA x VENTANA centrados en `centro` (px del recorte grande), con giro/escala/espejo -> ENTRADA."""
    n, lado = len(X), X.shape[-1]
    T = torch.zeros(n, 2, 3, device=dev)
    k = VENTANA / lado * esc
    T[:, 0, 0] = torch.cos(ang) * k * espejo; T[:, 0, 1] = -torch.sin(ang) * k
    T[:, 1, 0] = torch.sin(ang) * k * espejo; T[:, 1, 1] = torch.cos(ang) * k
    T[:, :, 2] = centro / lado * 2 - 1
    g = F.affine_grid(T, (n, 3, ENTRADA, ENTRADA), align_corners=False)
    return F.grid_sample(X, g, padding_mode="reflection", align_corners=False), T


def a_ventana(T, punto, lado):
    """punto (px del recorte grande) -> coordenadas del mapa de calor del recorte T."""
    p = punto / lado * 2 - 1
    q = torch.linalg.solve(T[:, :, :2], (p - T[:, :, 2]).unsqueeze(-1))[..., 0]
    return (q + 1) / 2 * MAPA - 0.5


def luz(x):
    n = len(x)
    # el color de la casilla no debe servir de pista: permutar canales, invertir tono o quitar el color
    perm = torch.stack([torch.randperm(3, device=dev) for _ in range(n)])
    x = torch.where((torch.rand(n, 1, 1, 1, device=dev) < 0.6), x.gather(1, perm[:, :, None, None].expand_as(x)), x)
    x = torch.where((torch.rand(n, 1, 1, 1, device=dev) < 0.2), x.mean(1, keepdim=True).expand_as(x), x)
    # y las casillas pueden tener cualquier tono: mezcla aleatoria de canales
    mezcla = torch.eye(3, device=dev)[None] + (torch.rand(n, 3, 3, device=dev) - 0.5) * 0.5
    x = torch.einsum("nij,njhw->nihw", mezcla, x).clamp(0, 1)
    x = x.clamp(1e-3, 1) ** torch.exp((torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 1.2)
    x = x * torch.exp((torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 1.0)
    x = x * torch.exp((torch.rand(n, 3, 1, 1, device=dev) - 0.5) * 0.5)
    gris = x.mean(1, keepdim=True)
    x = gris + (x - gris) * (0.4 + 1.2 * torch.rand(n, 1, 1, 1, device=dev))
    # sombras: media imagen mas oscura con borde suave
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, x.shape[-1], device=dev), torch.linspace(-1, 1, x.shape[-1], device=dev), indexing="ij")
    a = torch.rand(n, device=dev) * 6.28
    s = torch.sigmoid((torch.cos(a)[:, None, None] * xx + torch.sin(a)[:, None, None] * yy - (torch.rand(n, device=dev) - 0.5)[:, None, None]) * 12)
    x = x * (1 - s[:, None] * 0.55 * (torch.rand(n, 1, 1, 1, device=dev) < 0.5))
    m = torch.rand(n, device=dev) < 0.3
    if m.any():
        x[m] = F.avg_pool2d(x[m], 3, 1, 1)
    return (x + torch.randn_like(x) * 0.04 * torch.rand(n, 1, 1, 1, device=dev)).clamp(0, 1)


def entrenar(X, esperado, real, px_mm, epocas=500, semilla=0):
    torch.manual_seed(semilla)
    red = Red().to(dev)
    opt = torch.optim.AdamW(red.parameters(), 3e-3, weight_decay=0.05)
    lote = 48
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epocas * (len(X) // lote + 1))
    yy, xx = torch.meshgrid(torch.arange(MAPA, device=dev).float(), torch.arange(MAPA, device=dev).float(), indexing="ij")
    red.train()
    for _ in range(epocas):
        for idx in torch.randperm(len(X), device=dev).split(lote):
            n = len(idx)
            # la expectativa puede estar mal hasta 8 mm en cualquier direccion
            centro = esperado[idx] + (torch.rand(n, 2, device=dev) - 0.5) * 16 * px_mm[idx, None]
            x, T = recortar(X[idx], centro, (torch.rand(n, device=dev) - 0.5) * 0.5, 1 + (torch.rand(n, device=dev) - 0.5) * 0.3,
                            torch.randint(0, 2, (n,), device=dev) * 2.0 - 1)
            p = a_ventana(T, real[idx], X.shape[-1])
            objetivo = torch.exp(-((xx[None] - p[:, 0, None, None]) ** 2 + (yy[None] - p[:, 1, None, None]) ** 2) / (2 * 1.2 ** 2))
            objetivo = (objetivo / objetivo.sum((1, 2), keepdim=True).clamp(min=1e-9)).flatten(1)
            perdida = -(objetivo * F.log_softmax(red(luz(x)).flatten(1), 1)).sum(1).mean()
            opt.zero_grad(); perdida.backward(); opt.step(); plan.step()
    return red.eval()


@torch.no_grad()
def predecir(red, X, centro):
    """-> (posicion en px del recorte grande, mapa de probabilidad (n, 32, 32), concentracion)"""
    n = len(X)
    cero, uno = torch.zeros(n, device=dev), torch.ones(n, device=dev)
    mapas = 0
    for espejo in (1.0, -1.0):
        x, T = recortar(X, centro, cero, uno, uno * espejo)
        p = F.softmax(red(x).flatten(1), 1).view(n, MAPA, MAPA)
        mapas = mapas + (p if espejo > 0 else p.flip(-1))
    p = mapas / 2
    _, T = recortar(X, centro, cero, uno, uno)
    pico = p.flatten(1).argmax(1)
    cy, cx = (pico // MAPA).float(), (pico % MAPA).float()
    yy, xx = torch.meshgrid(torch.arange(MAPA, device=dev).float(), torch.arange(MAPA, device=dev).float(), indexing="ij")
    cerca = ((xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2) <= 9
    w = p * cerca
    peso = w.sum((1, 2))
    u = torch.stack([(w * xx).sum((1, 2)) / peso, (w * yy).sum((1, 2)) / peso], 1)
    q = (u + 0.5) / MAPA * 2 - 1
    pos = (torch.bmm(T[:, :, :2], q.unsqueeze(-1))[..., 0] + T[:, :, 2] + 1) / 2 * X.shape[-1]
    return pos, p, peso


def cargar():
    d = np.load(Path(__file__).resolve().parents[1] / "calibrado" / (sys.argv[2] if len(sys.argv) > 2 else "datos_muneca.npz"))
    X = torch.from_numpy(d["X"]).permute(0, 3, 1, 2).float().div(255).to(dev)
    t = lambda k: torch.from_numpy(d[k]).float().to(dev)
    return X, t("esperado"), t("real"), t("px_mm"), d


def main():
    X, esperado, real, px_mm, d = cargar()
    montaje = torch.from_numpy(d["montaje"]).to(dev)
    if sys.argv[1] == "final":
        red = entrenar(X, esperado, real, px_mm)
        torch.save(red.state_dict(), AQUI / "red_muneca.pt")
        print("guardado red_muneca.pt")
        return
    torch.manual_seed(5)
    desvio = (torch.rand(len(X), 2, device=dev) - 0.5) * 12 * px_mm[:, None]           # expectativa mal hasta 6 mm
    # dos examenes: "montaje" = fondo de otro color que nunca vio; "piezas" = piezas apartadas (ambos colores entrenados)
    claves = [f"{a}{b}" for a, b in zip(d["montaje"], d["casilla"])]
    unicas = sorted(set(claves))
    np.random.default_rng(0).shuffle(unicas)
    cortes = [(f"piezas apartadas {i + 1}/4", torch.tensor([k in unicas[i::4] for k in claves], device=dev)) for i in range(4)]
    cortes += [(f"montaje {m + 1} entero", montaje == m) for m in montaje.unique().tolist()]
    if sys.argv[1] == "examen3":                      # solo: entrenar con las tandas 1 y 2, examinar en la 3
        cortes = [("tanda 3 entera", montaje == 2)]
    juntos = []
    for titulo, apartadas in cortes:
        tr, te = (~apartadas).nonzero()[:, 0], apartadas.nonzero()[:, 0]
        red = entrenar(X[tr], esperado[tr], real[tr], px_mm[tr])
        for nombre, centro in (("expectativa normal", esperado[te]), ("expectativa mal hasta 6 mm", esperado[te] + desvio[te])):
            pos, _, peso = predecir(red, X[te], centro)
            err = (torch.linalg.norm(pos - real[te], dim=1) / px_mm[te]).cpu().numpy()
            sin = (torch.linalg.norm(centro - real[te], dim=1) / px_mm[te]).cpu().numpy()
            if titulo.startswith("piezas"):
                juntos.append((nombre, err, sin))
            print(f"{titulo:20s} ({len(te):3d} fotos), {nombre:26s}: red {np.median(err):.1f} mm (9 de cada 10 < {np.percentile(err, 90):.1f}, peor {err.max():.1f}) | sin vision {np.median(sin):.1f} (p90 {np.percentile(sin, 90):.1f})")

    for nombre in ("expectativa normal", "expectativa mal hasta 6 mm") if juntos else ():
        e = np.concatenate([a for n_, a, _ in juntos if n_ == nombre]); s_ = np.concatenate([b for n_, _, b in juntos if n_ == nombre])
        print(f"TOTAL piezas nunca vistas, {nombre:26s}: red mediana {np.median(e):.2f} mm, p90 {np.percentile(e, 90):.2f} | sin vision mediana {np.median(s_):.2f}, p90 {np.percentile(s_, 90):.2f}")


if __name__ == "__main__":
    main()
