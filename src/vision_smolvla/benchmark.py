#!/usr/bin/env python3
"""Mide SmolVLA y YOLO con fotos guardadas, utilizando la GPU local."""
import os
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
from threading import Barrier
from time import perf_counter

import cv2
import numpy as np
import torch


PROYECTO = Path(__file__).resolve().parents[1]
ENTORNO = Path(os.environ.get("SO101_SMOLVLA_DIR", PROYECTO / "vision_smolvla/entorno"))
TAREA = "Center the gripper above the black pawn on d4."


def decodificar(jpeg, modo):
    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), modo)
    if img is None:
        raise ValueError("no se pudo decodificar el fotograma")
    return img


def tensor_rgb(jpeg):
    img = cv2.cvtColor(decodificar(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1)


def cargar_smol(checkpoint, backbone):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla import SmolVLAPolicy

    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = "cuda"
    # El checkpoint completo incluye la rama visual. La carga estricta comprueba
    # que esos pesos estén presentes sin descargar otro juego de pesos del VLM.
    cfg.load_vlm_weights = False
    cfg.vlm_model_name = str(backbone)
    modelo = SmolVLAPolicy.from_pretrained(checkpoint, config=cfg, strict=True)
    modelo.model.vlm_with_expert.vlm.to(torch.bfloat16)
    pre, post = make_pre_post_processors(
        modelo.config, str(checkpoint),
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "tokenizer_processor": {"tokenizer_name": str(backbone)},
        },
    )
    return modelo, pre, post


def bloque_smol(modelo, pre, post, estado, fotos):
    fija, muneca = fotos
    lote = pre(
        {
            "observation.images.camera1": tensor_rgb(fija),
            "observation.images.camera2": tensor_rgb(muneca),
            "observation.state": estado,
            "task": TAREA,
        }
    )
    acciones = post(modelo.predict_action_chunk(lote)).detach().cpu().numpy()
    if acciones.shape != (1, modelo.config.chunk_size, 6) or not np.isfinite(acciones).all():
        raise ValueError(f"bloque de acciones inválido: {acciones.shape}")
    return list(acciones.shape)


def detectar_yolo(modelo, imgsz, fotos):
    img = decodificar(fotos[0], cv2.IMREAD_COLOR)
    resultados = modelo.predict(img, device=0, imgsz=imgsz, conf=0.25, quantize=16, verbose=False)
    return int(resultados[0].boxes.data.detach().cpu().shape[0])


def medir(funcion, stream, entrada, barrera=None):
    if barrera is not None:
        barrera.wait()
    inicio = perf_counter()
    with torch.inference_mode(), torch.cuda.stream(stream):
        salida = funcion(entrada)
        stream.synchronize()
    return (perf_counter() - inicio) * 1000, salida


def resumen(tiempos):
    return {
        "p50_ms": round(float(np.percentile(tiempos, 50)), 1),
        "p95_ms": round(float(np.percentile(tiempos, 95)), 1),
        "max_ms": round(max(tiempos), 1),
    }


def vram():
    return {
        "activa_pico_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "reservada_pico_mib": round(torch.cuda.max_memory_reserved() / 2**20),
    }


def informar(fase, pasos, datos):
    print(json.dumps({"fase": fase, "pasos": pasos, **datos}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=ENTORNO / "model")
    ap.add_argument("--backbone", type=Path, default=ENTORNO / "backbone")
    ap.add_argument("--yolo", type=Path, default=PROYECTO / "vision_yolo/runs/base/weights/best.pt")
    ap.add_argument("--fija", type=Path, default=PROYECTO / "vision_yolo/real_nueva/A_normal.jpg")
    ap.add_argument("--muneca", type=Path, default=PROYECTO / "reports/centrado/ultima_hover.jpg")
    ap.add_argument("--estado", type=float, nargs=6, default=[0.0] * 6)
    ap.add_argument("--muestras", type=int, default=30)
    ap.add_argument("--pasos", type=int, nargs="+", default=[10, 4])
    ap.add_argument("--imgsz-yolo", type=int, default=1280)
    ap.add_argument("--json", type=Path, default=ENTORNO / "benchmark.json")
    a = ap.parse_args()
    if a.muestras < 2 or min(a.pasos) < 1:
        ap.error("se requieren al menos dos muestras y pasos positivos")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA no está disponible en este entorno")
    torch.set_num_threads(4)
    print(f"GPU {torch.cuda.get_device_name()} | torch {torch.__version__}", flush=True)
    fotos = a.fija.read_bytes(), a.muneca.read_bytes()
    estado = torch.tensor(a.estado, dtype=torch.float32)
    modelo, pre, post = cargar_smol(a.checkpoint, a.backbone)
    smol = partial(bloque_smol, modelo, pre, post, estado)
    stream_smol = torch.cuda.Stream()
    stream_yolo = torch.cuda.Stream()
    torch.cuda.synchronize()
    resultado = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "muestras_por_fase": a.muestras,
        "fija": str(a.fija),
        "muneca": str(a.muneca),
        "estado_de_prueba": a.estado,
        "checkpoint": str(a.checkpoint),
        "pesos_yolo": str(a.yolo),
        "imgsz_yolo": a.imgsz_yolo,
        "hilos_cpu_torch": torch.get_num_threads(),
        "resultados": {},
    }
    for pasos in a.pasos:
        modelo.config.num_steps = pasos
        for _ in range(5):
            _, forma = medir(smol, stream_smol, fotos)
        torch.cuda.reset_peak_memory_stats()
        tiempos = [medir(smol, stream_smol, fotos)[0] for _ in range(a.muestras)]
        datos = {"smolvla": resumen(tiempos), "vram": vram(), "forma_bloque": forma}
        resultado["resultados"][str(pasos)] = {"smolvla_solo": datos}
        informar("smolvla_solo", pasos, datos)

    from ultralytics import YOLO

    yolo = partial(detectar_yolo, YOLO(a.yolo), a.imgsz_yolo)
    for _ in range(5):
        medir(yolo, stream_yolo, fotos)
    torch.cuda.synchronize()
    for pasos in a.pasos:
        modelo.config.num_steps = pasos
        fases = resultado["resultados"][str(pasos)]
        for _ in range(3):
            medir(yolo, stream_yolo, fotos)
            medir(smol, stream_smol, fotos)
        torch.cuda.reset_peak_memory_stats()
        ts, ty = [], []
        for _ in range(a.muestras):
            ty.append(medir(yolo, stream_yolo, fotos)[0])
            ts.append(medir(smol, stream_smol, fotos)[0])
        fases["turnos"] = {
            "smolvla": resumen(ts),
            "yolo": resumen(ty),
            "smolvla_con_un_yolo_delante": resumen([s + y for s, y in zip(ts, ty)]),
            "vram": vram(),
        }
        informar("turnos", pasos, fases["turnos"])

        ts, ty = [], []
        with ThreadPoolExecutor(max_workers=2) as hilos:
            for i in range(a.muestras + 5):
                if i == 5:
                    torch.cuda.reset_peak_memory_stats()
                barrera = Barrier(2)
                fy = hilos.submit(medir, yolo, stream_yolo, fotos, barrera)
                fs = hilos.submit(medir, smol, stream_smol, fotos, barrera)
                y, s = fy.result()[0], fs.result()[0]
                if i >= 5:
                    ty.append(y)
                    ts.append(s)
        fases["simultaneo"] = {"smolvla": resumen(ts), "yolo": resumen(ty), "vram": vram()}
        informar("simultaneo", pasos, fases["simultaneo"])
        a.json.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n")
    print(f"Resultados guardados en {a.json}")


if __name__ == "__main__":
    main()
