# Control y Visión de un brazo SO-101 para jugar ajedrez

![Partida real del robot: timelapse de la cámara fija](media/partida_robot_timelapse.gif)

*Timelapse de una partida real del 8 de diciembre de 2026: el robot juega con negras y da mate en 34 jugadas suyas. Son las 34 fotos de la cámara fija tomadas tras cada jugada (no es un vídeo continuo), recortadas para mostrar solo el robot y el tablero.*

Proyecto del curso **Robótica Avanzada** (Mecatrónica, UTEC) de **José Rey Solé** ([@jose-rey-sole](https://github.com/jose-rey-sole)), desarrollado en equipo.

> ⚠️ **COMPLETAR antes de publicar:** equipo `[nombres de los integrantes]` · profesor `[nombre]` · feria `[nombre y fecha de la feria]`. Ver también las secciones «Mi contribución» y «Aporte del equipo».

## Resumen

Un brazo robótico SO-101 de bajo costo juega partidas de ajedrez completas, con piezas físicas, contra personas. El motor es **Stockfish**, con Elo ajustable desde el visor (de 1350 a 2850), y el brazo juega con negras. Una persona mueve sus piezas a mano; el sistema lee la jugada con una **cámara fija**, decide la respuesta, la ejecuta con el brazo y corrige con una **cámara montada en la muñeca** antes de agarrar cada pieza. El proyecto ganó la feria `[COMPLETAR: nombre/fecha]` y fue seleccionado para **Demo Mode**.

El sistema combina visión con dos cámaras, detección y clasificación de piezas con redes neuronales, corrección visual de la posición del agarre (PBVS e IBVS), cinemática inversa calibrada, optimización de trayectorias y control dinámico del brazo. Más abajo se detalla qué técnica está realmente en el flujo de la partida y cuál es solo un módulo experimental.

## El problema

Jugar al ajedrez con un brazo de bajo costo es difícil por tres razones:

1. **Precisión.** Las piezas impresas en 3D tienen una base de unos 21 mm y las casillas miden unos 3 cm, de modo que una vecina queda a pocos milímetros de los dedos. Los servos baratos tienen holguras y vibran, y la cinemática «de catálogo» del brazo se equivoca por varios milímetros (en el robot real, el lazo abierto llegó con un error medio de 8,3 mm; ver *Resultados*).
2. **Percepción.** Hay que entender el tablero con luz variable y saber qué jugó la persona sin confundir piezas negras con sombras.
3. **Robustez.** Una partida son decenas de movimientos seguidos: un agarre fallido o una pieza tumbada la arruinan, y el robot trabaja junto a una persona.

## Arquitectura

```mermaid
flowchart TB
    subgraph PER["Percepción"]
        CF["Cámara fija 1080p<br/>retícula del tablero + lectura por casilla"]
        CM["Cámara de muñeca<br/>centrado fino de la pieza"]
    end
    subgraph JUE["Juego"]
        GM["Gestor de partida<br/>python-chess + Stockfish (Elo ajustable)"]
        UI["Visor web + gemelo digital MuJoCo<br/>127.0.0.1:8770"]
    end
    subgraph PLA["Planificación del movimiento"]
        PA["Camino A (feria)<br/>IK + trayectoria QP + PBVS/IBVS"]
        PB["Camino B (--calibrado)<br/>IK calibrada + holguras entre piezas"]
    end
    subgraph CTL["Control y hardware"]
        CT["Controlador por articulación<br/>cartesiano / dinámica inversa / Slotine-Li + regla ILC"]
        BUS["Bus serie Feetech STS3215"]
        ARM["SO-101 + pinza Robonine"]
    end
    CF -- "jugada de la persona" --> GM
    GM --> UI
    GM -- "jugada del robot (UCI)" --> PA
    GM -- "jugada del robot (UCI)" --> PB
    CF -- "PBVS look-and-move" --> PA
    CM -- "corrección XY antes de agarrar" --> PA
    CM -- "mirar y corregir en la bajada" --> PB
    PA --> CT
    PB --> CT
    CT --> BUS --> ARM
    ARM -. "encoders" .-> CT
```

**Flujo de una jugada.** (1) La cámara fija detecta que la persona movió y el sistema infiere la jugada legal; (2) `python-chess` actualiza el estado y Stockfish responde; (3) se convierte la respuesta en pasos físicos (captura a una caja, enroque, coronación); (4) el planificador genera la trayectoria PARK → casilla → destino → PARK; (5) la cámara de muñeca corrige el punto de agarre; (6) el controlador sigue la trayectoria sobre el bus de servos; (7) la cámara fija confirma el tablero.

Hay **dos caminos de movimiento** que conviven en el código:

- **Camino A, el de la feria** (`src/control/campana.py` + `pick_place_real.py`): cinemática inversa por mínimos cuadrados amortiguados, trayectoria optimizada, corrección visual PBVS/IBVS y controlador cartesiano en lazo cerrado.
- **Camino B, el calibrado** (`./jugar.sh --calibrado`, `src/calibrado/`): cinemática calibrada con el robot real, planificación con holguras contra las piezas vecinas, controlador dinámico (Slotine-Li adaptativo) y una regla de corrección aprendida (ILC). Es el que se usó en la partida del GIF.

### Qué técnica hay realmente en el código

| Técnica | Dónde | Estado verificado en el código |
|---|---|---|
| **Doble cámara** | `src/camera_calib/cameras.py`, `servidor_camaras.py` | En uso. Fija (Redragon 1080p, cenital) y de muñeca (Arducam 5 MP, *eye-in-hand*), cada una con sus intrínsecos |
| **Stockfish con Elo ajustable** | `src/control/jugar.py` (`UCI_LimitStrength` / `UCI_Elo`) | En uso. El Elo se lee del visor antes de cada jugada del robot |
| **YOLO** | `src/vision_yolo/` | YOLO11s ajustado a las 12 clases de pieza. Es **detección con cajas** (`task: detect`), **no segmentación**. Entrenado y evaluado, pero **no está integrado en la partida** |
| **Lectura del tablero en la partida** | `src/control/vision_temporal.py`, `src/vision_red/` | En uso. Resta de fondo con lectura temporal, o (opción `--vision_red`) una CNN por casilla (vacía/blanca/negra) |
| **Segmentación / localización en la muñeca** | `src/vision_red/red_muneca.py`, `src/calibrado/mirar.py` | Una CNN que devuelve un **mapa de calor** de dónde está la pieza en el recorte de la cámara de muñeca. No es YOLO |
| **PBVS** | `src/camera_calib/servo_hibrido.py` (`BaseFija`, `PBVS`) | En la ruta de la feria se usa la variante *look-and-move* con la cámara fija (una medida, luego mover). El lazo cerrado con un marcador ArUco en la pinza es opcional (`--servo_hibrido`) y la calibración incluida de ese marcador es **provisional** |
| **IBVS** | `servo_hibrido.py` (`IBVS`), `ibvs_casilla.py`, `ibvs_ficha.py`, `agarre_local.py` | En uso con `--vision_hibrida`: corrige hasta 8 iteraciones con tolerancia de 1,5 mm. En el camino B se sustituye por una única medida *mirar y corregir* con la red de muñeca |
| **Optimización de trayectorias** | `src/control/opt_trayectoria.py`, `tvlqr.py`, `src/aprendizaje/` | `opt_trayectoria.py` (QP de jerk mínimo) se usa en el camino A. `tvlqr.py` (TV-LQR) se probó y **no está integrado**. `aprendizaje/` contiene una regla ILC (usada en el camino B) y una búsqueda con Optuna (experimental) |
| **Control dinámico** | `src/dinamica/`, `src/calibrado/suave.py` | Identificación del modelo dinámico y varios controladores del curso (dinámica inversa, Slotine-Li, deslizantes, impedancia). En la partida se usa Slotine-Li |
| **Reinforcement Learning** | `src/rl/` | ⚠️ **No forma parte del flujo del ajedrez.** Es un experimento de PPO en Isaac Lab sobre una tarea de llegar a una pose de juntas; solo hay corridas de prueba. Ver `src/rl/LEEME.md` |
| **VLA (SmolVLA)** | `src/vision_smolvla/` | Experimento de centrado con un modelo de lenguaje-visión-acción. Opcional |

## Mi contribución

> ⚠️ **COMPLETAR.** El texto de abajo es un **borrador basado en el reparto previsto en la especificación inicial del proyecto y en el código de este repositorio**. El repositorio no registra quién escribió cada parte: confírmalo o corrígelo antes de publicar.

*Robótica y percepción:*

- Planificador de movimiento del brazo: cinemática inversa, trayectorias, secuencia de agarre y suelta, capturas y enroque (`src/control/`, `src/calibrado/`).
- Percepción: detección de ocupación y de la jugada humana, centrado fino con la cámara de muñeca, redes de percepción y el detector YOLO (`src/camera_calib/`, `src/vision_red/`, `src/vision_yolo/`).
- Calibración geométrica del robot y del tablero, identificación del modelo dinámico y controladores (`src/calibrado/`, `src/dinamica/`).

`[COMPLETAR: lo que hiciste tú y no esté arriba, con ejemplos concretos]`

## Aporte del equipo

> ⚠️ **COMPLETAR.** Escribe aquí quién hizo qué. Partes del repositorio que probablemente haya que atribuir: el gestor de partida y la lectura de jugadas (`src/control/jugar.py`, `vision_temporal.py`), el visor web (`src/control/visor/`), y el diseño físico (tablero, piezas y montaje, en `hardware/`).

| Integrante | Aporte |
|---|---|
| `[nombre]` | `[…]` |
| `[nombre]` | `[…]` |
| José Rey Solé | Ver «Mi contribución» |

Profesor: `[nombre]`.

## Resultados

Los números de esta sección salen de archivos incluidos en `results/` (ver `results/LEEME.md` para el detalle y los límites de cada medida).

### Partida completa del 2026-12-08 (verificable)

Una partida real contra una persona: 68 medias jugadas, terminó en **mate del robot**. De los 44 movimientos del brazo, **44 se completaron** (9 capturas llevadas a la caja). Mediana de 22,0 s por movimiento, vibración pico mediana de 0,76°, desvío medio de la punta respecto al plan de 2,85 mm (según encoders). Fuente: `results/partida_2026-12-08/`.

### Control del brazo en el robot real (verificable, con límites)

Error de llegada medio, trayectoria de 6 puntos, una corrida por controlador, medido con encoders: **8,3 mm** con cinemática inversa sola, **0,48 mm** con dinámica inversa + PID y **0,55 mm** con el controlador adaptativo. No es una medida independiente y las diferencias entre los dos últimos están dentro de la variación del robot. Fuente: `results/control_dinamico/`.

### Percepción (verificable, con límites)

Red de muñeca: error mediano de **1,24 mm** (p90 2,44 mm) en piezas de montajes no vistos, sobre fotos guardadas. Red por casilla de la cámara fija: 192/192 casillas en un montaje retenido (un solo montaje). Fuente: `results/percepcion/`.

### Reportado por el equipo (sin registros en este repositorio)

Según el equipo, el sistema se probó con unas 10 personas en más de 60 partidas sin derribar piezas, y ganó la feria. **Los registros incluidos aquí no permiten comprobar esas cifras:** el CSV de la partida del 8 de diciembre no anota si una pieza vecina se movió. Para comprobarlo hay que añadir los registros o el recuento de esas partidas.

### Historial honesto

Un informe anterior (27-nov, partidas previas a la calibración geométrica) documenta que en 4 partidas se completaron 35 de 38 jugadas del robot y que en 11 de 38 se movió alguna vecina (`results/historico_2026-11-27/`). Las mejoras posteriores (calibración, planificación con holguras) no se midieron con ese mismo criterio.

### Pruebas automáticas

`cd src && ./py.sh -m pytest -q tests` → **145 pasan, 2 fallan** en esta copia. Los dos fallos ocurren **igual en el código original con los mismos datos**: `test_ruta_alta_reduce_duracion…` (altura mínima de 97,9 mm frente a un umbral de 100 mm) y `test_calibracion_de_la_vista_lateral` (probablemente porque la retícula `lattice_fija_px.npy`, que `jugar.py` regenera en cada partida, ya no corresponde a la foto antigua con la que se escribió el test). Los tests no usan el robot.

## Hardware

SO-101 *follower* con servos Feetech STS3215, pinza Robonine de cremallera-piñón, dos cámaras USB (fija y de muñeca), tablero impreso sobre un tablón y piezas impresas en 3D. Detalle, modelos y licencias en [`hardware/LEEME.md`](hardware/LEEME.md) y [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

| Cámara de muñeca durante un agarre | Gemelo digital en MuJoCo |
|---|---|
| ![Secuencia de agarre vista desde la muñeca](media/camara_muneca_secuencia_agarre.jpg) | ![Gemelo digital MuJoCo](media/gemelo_digital_mujoco.jpg) |

## Cómo ejecutarlo

Probado con Python 3.10 en Ubuntu 22.04.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install stockfish                # el código lo espera en /usr/games/stockfish
export SO101_PYTHON="$PWD/.venv/bin/python"
cd src
```

**Sin robot** (seguro, no mueve nada):

```bash
./py.sh -m pytest -q tests                                    # pruebas
./py.sh control/sim_demo.py --mode closed_loop                # pick & place e2->e4 en simulación (éxito)
./py.sh control/sim_demo.py --mode open_loop --miscal_deg 2   # mismo con 2° de mala calibración y sin realimentación (falla)
./py.sh control/visor/servidor.py --simulado --abrir          # visor con brazo simulado en http://127.0.0.1:8770
```

**Con el robot real** (léete antes «Seguridad»). Esta preparación **no se probó con el robot**.

1. Calibra los servos con LeRobot (`--robot.id=my_follower`) y revisa `configs/config.yaml` (`real_robot.port`, `joint_map`).
2. Copia la calibración de referencia con `bash scripts/instalar_calibracion.sh` **solo si tu montaje es idéntico**; si no, recalibra (`src/camera_calib/`, `src/calibrado/`, `calibration/LEEME.md`).
3. Varios scripts sueltos (por ejemplo `go_square.py`, `gestos.py`) planean sin mover el brazo por defecto y solo actúan con `--go`. **`jugar.sh` en cambio sí mueve el robot**, salvo que le pases `--sin_robot`.
4. Partida completa, camino calibrado con CNN por casilla (necesita GPU NVIDIA y PyTorch, ver `requirements.txt`):

```bash
cd src
./jugar.sh --turno_rapido --centrado_rapido --calibrado --vision_red
# --continuar retoma la última partida; --sin_robot prueba el flujo sin mover el brazo (tú haces también las jugadas del robot)
```

Variables útiles: `SO101_TORCH_PYTHON` (intérprete con PyTorch), `SO101_LEROBOT_PYTHON` (intérprete con LeRobot), `SO101_LENTO=1` (tiempos conservadores), `SO101_VEL_ESCALA` (0,2–1,0).

## Seguridad

- **No hay paro de emergencia por software en este código.** Ten la mano en el interruptor de la fuente de alimentación y el espacio de trabajo despejado en cada ejecución.
- **Apaga la fuente antes de tocar el robot o apretar tornillos.** Un tornillo suelto sobre los bornes de la placa de servos puede provocar un cortocircuito.
- Lo que sí hay: guardas de corriente y de temperatura (`--max_temp`, 60 °C por defecto), parada por «lazo desbocado» (`--lead_stop_deg`), límites articulares, espera térmica si el hombro pasa de 48 °C, y en el camino calibrado una planificación que exige holgura contra las piezas vecinas.
- Desde el 8 de diciembre el camino calibrado **no corta la partida por vibración** (`SO101_CON_CORTE=1` lo restaura).
- Empieza siempre en simulación y con velocidad reducida; prueba un movimiento a la vez fuera de una partida.

## Limitaciones

- **Calibración específica de un montaje.** Las calibraciones incluidas valen para este robot, estas cámaras y este tablero; cualquier cambio exige recalibrar.
- **Una sola unidad de robot, una sola partida documentada con datos.** No hay estadísticas con muchas partidas en este repositorio.
- La visión depende de la luz y del montaje; la cámara fija se movió varias veces durante el desarrollo y hubo que realinearla. La cámara de muñeca sufrió desconexiones USB.
- La red de muñeca y la de casillas requieren **GPU NVIDIA** (el código usa CUDA).
- Coronación: el robot mueve el peón y **pide a la persona que lo cambie** por la pieza elegida.
- YOLO no está integrado y el RL no forma parte del flujo (ver tabla de técnicas).
- La ruta de la feria desactiva comprobaciones de simulación y colisión (`docs/FLUJO_SIN_VERIFICACION.md`); el camino calibrado sí planifica con holguras.
- Hay un fallo de nombre indefinido (`q_meas`) en `src/control/pick_place_real.py` (rama `espera_pose`) que viene del código original.
- Las masas e inercias del modelo de simulación son asumidas, no pesadas.

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| `src/control/` | Partida (`jugar.py`), cinemática, controlador, pick & place, visor web (`visor/`), gestos |
| `src/camera_calib/` | Cámaras, calibración, PBVS/IBVS, localización del tablero |
| `src/calibrado/` | Cinemática calibrada y planificador con holguras (camino B) |
| `src/dinamica/` | Identificación del modelo dinámico y controladores del curso |
| `src/vision_red/` | CNN por casilla y red de muñeca (con sus pesos de 3 MB) |
| `src/vision_yolo/` | Detector YOLO (sin dataset ni pesos) |
| `src/aprendizaje/` | ILC, gemelo MuJoCo del bus, búsqueda con Optuna |
| `src/rl/`, `src/vision_smolvla/` | Experimentos de RL y SmolVLA |
| `src/tools/`, `src/tests/` | Utilidades y pruebas |
| `configs/` | `config.yaml` (robot, tablero), masas, pose de reposo, gestos |
| `calibration/` | Intrínsecos de las cámaras y calibración de referencia |
| `hardware/` | Modelos MuJoCo y exportación del diseño Fusion |
| `media/` | GIF y fotos |
| `results/` | Registros de la partida, controladores, percepción y YOLO |
| `docs/` | Cinemática y control, flujo de la feria, guía de prueba, YOLO |

## Créditos y licencias

Basado en el diseño abierto del brazo **SO-101** (TheRobotStudio), la pinza **Robonine**, **LeRobot** (Hugging Face), **MuJoCo**, **Stockfish**, **python-chess**, OpenCV, PyTorch y Ultralytics YOLO. Las piezas del visor son **Maestro** de sadsnake1 vía Lichess (CC BY-NC-SA 4.0).

**Este repositorio aún no tiene licencia elegida.** Varias dependencias son copyleft (python-chess y Stockfish, GPL; Ultralytics, AGPL) y las piezas del visor son no comerciales; lee [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) antes de añadir un `LICENSE`.
