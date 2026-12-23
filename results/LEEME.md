# Resultados

Todo lo de esta carpeta son **registros reales** copiados de las corridas del proyecto. Cada cifra de abajo se calculó directamente de los archivos indicados. Lee la columna «Límites»: casi todas las medidas son internas (encoders o fotos del propio sistema), no mediciones independientes.

## Partida completa del 2026-12-08 — `partida_2026-12-08/`

Partida del robot (negras) contra una persona: 68 medias jugadas, terminó en **mate del robot** (`partida.pgn`, 0-1). `movimientos.csv` tiene una fila por movimiento del brazo.

| Medida (44 movimientos del brazo) | Resultado |
|---|---|
| Movimientos completados | 44 de 44 (`estado = completa`) |
| Capturas llevadas a la caja | 9 |
| Duración por movimiento | mediana 22,0 s (14,8 – 25,7 s) |
| Vibración pico (amplitud de la parte rápida del error articular) | mediana 0,76° (máx 1,16°) |
| Desvío medio de la punta respecto al plan (según encoders) | mediana 2,85 mm (1,8 – 3,7 mm) |
| Desvío p95 de la punta respecto al plan | mediana 9,9 mm |
| Temperatura máxima de servo | 40 – 42 °C |

**Límites.** El desvío es «punta medida con encoders contra la trayectoria planeada» (seguimiento), no la precisión de colocación de la pieza. El CSV no registra si alguna pieza vecina se movió o cayó. Es **una** partida.

## Controladores sobre el robot — `control_dinamico/`

Trayectoria de 6 puntos, sin carga, **una corrida por controlador**, error de llegada medido con encoders (`resultados_robot.json`, clave `0g|...`):

| Controlador | Llegada, media | Llegada, máx |
|---|---|---|
| Solo cinemática inversa (lazo abierto) | 8,29 mm | 10,24 mm |
| Dinámica inversa + PID | 0,48 mm | 1,45 mm |
| Adaptativo (Slotine-Li reducido) | 0,55 mm | 1,61 mm |

`curso_robot.json` compara 19 variantes de controlador/ganancia (una corrida cada una) y `repeticiones_*.json` repite varias de ellas en 3 rondas (carga 0 g y 106 g). **Límites:** medida por encoders (no independiente); en `curso_robot.json` una sola corrida por variante; las diferencias de unas décimas de milímetro entre controladores son pequeñas frente a la variación corrida a corrida del propio robot, así que no deben leerse como un ranking.

## Percepción — `percepcion/`

| Prueba | Resultado | Límites |
|---|---|---|
| Red de muñeca (centro de la pieza), piezas de montajes **no vistos** en el entrenamiento (`red_muneca_eval.txt`) | error mediano 1,24 mm, p90 2,44 mm | Evaluada sobre fotos guardadas, no en una jugada en vivo |
| Red por casilla de la cámara fija, montaje **retenido** (`reentrenar_hoy.txt`) | 192/192 casillas | Un solo montaje retenido, mismo día y cámara |
| Misma red, fotos del entrenamiento | 1216/1216 casillas | **No** es una medida de generalización |

## Detector YOLO11 — `yolo/`

Entrenamientos `base`, `real_v1`, `real_v2` (`results_*.csv`, `args_*.yaml`). Tarea `detect` (cajas, no segmentación). `real_v2` llegó a 96,2 % de piezas bien detectadas en luz tenue de las dos sesiones con las que se entrenó, es decir, una cifra **optimista**; en otra sesión independiente `real_v1` cayó a 67 %. El detector **no está integrado en la partida** (ver `docs/YOLO_detector_de_piezas.md`).

## Histórico del 2026-11-27 — `historico_2026-11-27/`

Informes anteriores a la calibración geométrica y al planificador con holguras. Se conservan por transparencia. Dicen, entre otras cosas, que en 4 partidas reales (38 jugadas del robot) se completaron 35 de 38 y que en 11 de 38 se movió alguna pieza vecina (5 con pieza caída o girada). **Las partidas del 2026-12-08 son posteriores y no están medidas con ese mismo criterio.**

## Calibración — `calibracion/`

Salida del ajuste de cinemática calibrada (`calibracion_cinematica_salida.txt`).
