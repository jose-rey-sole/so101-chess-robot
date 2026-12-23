#!/bin/bash
# Lanzador unico: ejecuta Python desde src/ con render sin ventana (MUJOCO_GL=egl).
#   SO101_PYTHON=/ruta/al/python ./py.sh control/sim_demo.py --mode closed_loop
# Si SO101_PYTHON no esta definido se usa python3 del PATH (activa antes tu entorno virtual).
cd "$(dirname "$0")"
MUJOCO_GL="${MUJOCO_GL:-egl}" exec "${SO101_PYTHON:-python3}" "$@"
