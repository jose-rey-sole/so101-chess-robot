#!/usr/bin/env python3
"""Apaga el torque de los 6 servos (con reintentos) y verifica. SUJETA EL BRAZO antes: cae por gravedad.
  PYTHONPATH=/dev/shm/so101-phase1-deps:/dev/shm/so101-phase0-deps python control/torque_off.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mirror_raw_readonly import Bus, IDS

b = Bus("/dev/ttyACM0")
for n, i in IDS.items():
    for k in range(5):
        r = b.pk.write1ByteTxRx(b.ph, i, 40, 0)
        if r[-2] == 0 and r[-1] == 0: break
        time.sleep(0.02)
    print(n, "torque off ->", "OK" if r[-2] == 0 and r[-1] == 0 else r)
time.sleep(0.3)
print("torque:", {n: b.r1(i, 40) for n, i in IDS.items()})
b.close()
