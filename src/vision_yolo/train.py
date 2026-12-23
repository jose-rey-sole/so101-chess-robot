#!/usr/bin/env python3
"""Fine-tuning de YOLO11 con las piezas del tablero (ejecutar con el venv ~/so101_yolo/.venv):
  python vision_yolo/train.py [--modelo yolo11s.pt] [--epochs 80] [--imgsz 1280] [--nombre base]"""
import argparse
from pathlib import Path
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--modelo", default="yolo11s.pt"); ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--imgsz", type=int, default=1280); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--nombre", default="base"); ap.add_argument("--data", default="dataset/data.yaml"); ap.add_argument("--patience", type=int, default=25); a = ap.parse_args()
m = YOLO(a.modelo)
m.train(data=str(ROOT / a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=str(ROOT / "runs"), name=a.nombre, exist_ok=True, patience=a.patience, workers=4, seed=0,
        device=0, cache="ram",
        hsv_h=0.02, hsv_s=0.6, hsv_v=0.5, degrees=0, translate=0.08, scale=0.25, fliplr=0.0, flipud=0.0, mosaic=0.5, close_mosaic=10, mixup=0.0, plots=False)
