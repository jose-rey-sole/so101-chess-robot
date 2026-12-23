#!/bin/bash
# Copia la calibracion de referencia (calibration/) a src/reports/, que es donde el codigo la busca en ejecucion.
# No sobrescribe archivos que ya existan. Esta calibracion es la del montaje original: con otro robot, camara o tablero hay que recalibrar.
set -e
cd "$(dirname "$0")/.."
mkdir -p src/reports
for d in calibration/*/; do
  n=$(basename "$d")
  [ "$n" = "patterns" ] && continue
  cp -rn "$d" src/reports/
  echo "calibration/$n -> src/reports/$n"
done
