"""Aumentos de luz y lista de clases, compartidos por build_dataset.py y build_dataset_real.py (sin dependencias de chess)."""
import numpy as np, cv2
CLASES = [f"{c}{p}" for c in "wb" for p in "PNBRQK"]          # wP wN wB wR wQ wK bP ... bK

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
