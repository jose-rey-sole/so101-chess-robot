"""Estado en vivo para el visor de camara (camera_calib/live_view.py): los scripts de movimiento publican aqui el TCP segun los encoders
y el objetivo; el visor lo dibuja sobre la imagen. Escritura atomica en reports/live_status.json. El visor NO toca el bus."""
import json, os, time
from pathlib import Path
PATH = Path(__file__).resolve().parent.parent / "reports" / "live_status.json"

def publish(label, tcp_mm=None, target_mm=None, phase="", error_mm=None):
    d = dict(ts=time.time(), label=label, phase=phase, tcp_mm=None if tcp_mm is None else [float(x) for x in tcp_mm],
             target_mm=None if target_mm is None else [float(x) for x in target_mm], error_mm=error_mm)
    tmp = str(PATH) + ".tmp"
    with open(tmp, "w") as f: json.dump(d, f)
    os.replace(tmp, PATH)
