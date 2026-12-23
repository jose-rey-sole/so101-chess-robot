# Licencias y créditos de terceros

Este repositorio **no tiene todavía una licencia propia elegida**. Hasta que se añada un archivo `LICENSE`, el código original queda con todos los derechos reservados por sus autores. Antes de elegirla, ten en cuenta las filas marcadas con ⚠️ (licencias copyleft o no comerciales que condicionan lo que se puede publicar junto).

La tabla indica la licencia declarada por cada proyecto; no es asesoría legal. La columna «Verificado» dice si la licencia se pudo comprobar en archivos de este proyecto o en el entorno instalado, o si es conocimiento general que debe confirmarse en la fuente.

## Incluido en el repositorio

| Componente | Dónde | Licencia | Verificado |
|---|---|---|---|
| Piezas de ajedrez **Maestro** (sadsnake1, vía Lichess) | `src/control/visor/web/piezas/*.svg` | ⚠️ CC BY-NC-SA 4.0 (**no comercial**, compartir igual) | Citada en el README original del proyecto; confirmar en el [COPYING de Lichess](https://github.com/lichess-org/lila/blob/master/COPYING.md) |
| Modelos 3D del brazo SO-101 (base, soportes de motor, eslabones) | `hardware/model/`, `hardware/fusion_export/` | Apache-2.0, ver [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt) (diseño abierto [SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100), TheRobotStudio) | Licencia declarada en el repositorio original |
| Pinza **Robonine** (cremallera-piñón) | `hardware/model/`, `hardware/fusion_export/` | CERN-OHL-P-2.0 para CAD y mallas ([repositorio original](https://github.com/roboninecom/SO-ARM100-101-Parallel-Gripper), © Robonine); las versiones hasta v0.3.1 se publicaron bajo GPL-3.0 | Licencia declarada en el repositorio original; aquí no consta de qué versión salió el CAD |
| **Piezas de ajedrez impresas** | `hardware/` | Propias del equipo | Diseñadas por el equipo, optimizadas para la sujeción con la pinza |
| Dedos, almohadillas TPU, tablón, tablero, soportes de cámara | `hardware/` | Sin licencia propia declarada | Forman parte del documento Fusion `Robot_workspace_prueba_gripper` del equipo |
| Servo STS3215 (geometría del CAD) | `hardware/model/` | ⚠️ Origen **por confirmar** | Puede ser CAD del fabricante (Feetech) o una versión simplificada |
| Calibraciones, pesos de red (`red_casillas.pt`, `red_muneca.pt`), datos y resultados | `calibration/`, `src/*/`, `results/` | Propios del equipo | Sí |

## Dependencias (no incluidas; se instalan aparte)

| Dependencia | Uso | Licencia | Nota |
|---|---|---|---|
| **python-chess** | Estado de partida y UCI | ⚠️ GPL-3.0-or-later | Copyleft: condiciona la licencia si se distribuye el código junto con la librería |
| **Stockfish** | Motor de ajedrez (`/usr/games/stockfish`, `apt install stockfish`) | ⚠️ GPL-3.0 | **No se incluye el binario**; se invoca como proceso externo por UCI |
| **Ultralytics YOLO11** (+ pesos derivados) | `src/vision_yolo` | ⚠️ AGPL-3.0 | Los pesos entrenados con él (`best.pt`) se excluyeron; si los publicas, heredan AGPL |
| MuJoCo | Simulación y gemelo digital | Apache-2.0 | Verificado en el entorno instalado (3.17.0) |
| feetech-servo-sdk | Bus de servos (`scservo_sdk`) | Unlicense | Verificado (`PKG-INFO` del paquete) |
| pyserial | Puerto serie | BSD | Verificado (`METADATA` del paquete) |
| LeRobot (Hugging Face) | Calibración y bus del SO-101 | Apache-2.0 | Conocimiento general; confirmar |
| OpenCV, NumPy, SciPy, PyYAML, PyTorch, Pinocchio, Optuna, trimesh, shapely, pytest, reportlab, Pillow, glfw | Varios | BSD / MIT / Apache-2.0 / HPND (según paquete) | Conocimiento general; confirmar en cada paquete |
| Isaac Lab / LeIsaac (solo `src/rl`) | Experimento de RL | BSD-3 / Apache-2.0 | No incluidos; ver `src/rl/LEEME.md` |

## Qué se excluyó por licencia o tamaño

- Binarios de Stockfish y entornos virtuales.
- Pesos de YOLO11 (`runs/*/weights/*.pt`, AGPL y 19 MB c/u).
- Datasets de fotos (`vision_yolo/dataset*`, `real_nueva/`), que contienen el entorno del laboratorio y a veces a personas.
- CAD completo (`.step`, `.f3d`) y la carpeta `vendor/` (SDK y pyserial; se instalan con pip).

## Notas sobre licencias

1. **GPL de python-chess y Stockfish.** Si distribuyes el proyecto como un todo, lo más simple es licenciar el código propio bajo GPL-3.0-or-later. Si prefieres una licencia permisiva (MIT/Apache-2.0), consulta si basta con declarar python-chess como dependencia externa.
2. **Piezas Maestro (no comercial).** Mantén esos SVG bajo CC BY-NC-SA 4.0 con atribución, o sustitúyelos por piezas propias si quieres uso comercial.
3. **Mallas de la pinza Robonine y del SO-101.** Conservan la licencia de sus proyectos originales (ver la tabla).
