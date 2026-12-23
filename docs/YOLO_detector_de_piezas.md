# Detector YOLO de piezas (cámara fija)

Notas de uso y estado de la parte YOLO, a fecha 2026-12-02.
**Aviso importante: es probable que la cámara fija se haya movido. Antes de capturar fotos o usar un modelo, hay que recalibrar el tablero (sección 4).**

## 1. Objetivo y estado

- Objetivo: sustituir la detección de piezas por resta de fondo (`camera_calib/ocupacion.py`), muy sensible al brillo, por un detector YOLO de 12 clases (`wP wN wB wR wQ wK bP bN bB bR bQ bK`) en la cámara fija.
- Estado: hay modelos entrenados, pero **no está integrado en la partida**. `jugar.py`/`partida.py` siguen usando la resta de fondo.
- El cuello de botella no es el entrenamiento: son **datos con la cámara fija y quieta**, con posiciones variadas.

## 2. Entorno

- Proyecto: `src/` (todo lo de YOLO está en `src/vision_yolo/`).
- **Entrenar e inferir (YOLO, GPU):** un entorno con PyTorch + Ultralytics (`python -I`) (PyTorch 2.11+cu128, Ultralytics 8.4.219; reconoce la RTX 5070 Ti, sm_120). 
- **Captura y etiquetas (python-chess, OpenCV):** el entorno del proyecto (`python -I`).
- Servidor de cámaras: `./py.sh camera_calib/servidor_camaras.py` (puerto 8766: `/fixed_raw.jpg` 1920x1080, `/wrist_raw.jpg`, y `/` con las dos en vivo).
- Ejecutar Python siempre con `-I`. No usar `pkill -f` con patrones que aparezcan en la propia línea de comandos (se mata a sí mismo).

## 3. Geometría del montaje (verificada)

- **Orientación en la imagen:** los rangos van a lo largo del eje horizontal (rango 8 a la IZQUIERDA, rango 1 a la DERECHA; blancas a la derecha) y las columnas a lo largo del vertical (`a` ABAJO, `h` ARRIBA). a1 = esquina inferior derecha. Se verificó en las vistas oblicuas y en la cenital. Si se cambia la cámara de lado, hay que volver a comprobarlo.
- Tablero de papel: 284 x 240.5 mm. Casilla: 35.5 mm a lo largo de las columnas (eje vertical de la imagen) x 30.06 mm a lo largo de los rangos (eje horizontal).
- Intrínsecos de la cámara fija: `camera_calib/intrinsics_global.yaml`. Alturas de pieza: `model/pieces_info.json` (peón 39, torre 44, caballo 52, alfil 54.5, dama 55, rey 63.5 mm).
- **Retícula:** 7x7 esquinas interiores, guardada como `.npy` (7,7,2) con fila 0 = arriba y columna 0 = izquierda de la imagen. Las casillas salen de esa retícula con la orientación de arriba (`file = 'abcdefgh'[7 - fila]`, `rango = 8 - columna`).

## 4. Calibrar el tablero (hacer SIEMPRE que la cámara o el tablero se muevan)

1. Fijar cámara y tablero con cinta (se movieron varias veces y eso invalidó fotos).
2. Tablero completamente vacío y brazo fuera de la imagen. Tomar la foto:
   `curl -s -o vacio.jpg http://127.0.0.1:8766/fixed_raw.jpg`
3. Detectar las 49 esquinas y revisar el dibujo:
   `python -I vision_yolo/rejilla_nueva.py vacio.jpg lattice.npy overlay.jpg`
   Los puntos deben caer en las intersecciones reales.
4. Guardar por sesión: `vision_yolo/real_nueva/partidas/<sesion>/lattice_sesion.npy` y `vacio_sesion.jpg`. La sesión base `20261201_232200` usa `real_nueva/lattice_nueva.npy` + `real_nueva/00_vacio.jpg`.
5. `build_dataset_real.py` se **niega** a usar una sesión (que no sea la base) sin su `lattice_sesion.npy`.
- La retícula del juego (`reports/phase5_handeye/lattice_fija_px.npy`) es otra cosa: la recalibra `jugar.py` al empezar cada partida. No tocarla desde aquí.

**Comprobar si la cámara se movió:** comparar los puntos del fondo fijo (brazo naranja, mesa, silla) con la foto del tablero vacío: emparejar puntos ORB fuera del tablero y estimar una afín (`cv2.estimateAffinePartial2D` con RANSAC). Movimiento > 2–3 px = recalibrar. La correlación de fase sobre una franja lateral **no es fiable** (en la franja derecha dio 527 px falsos).

## 5. Datos capturados

Todo en `vision_yolo/real_nueva/partidas/<sesion>/` con `registro.jsonl` (foto, FEN, luz, jugada, `estable`).

| Sesión | Qué es | Fotos | Calibración | Uso |
|---|---|---|---|---|
| `20261201_232200` | partida guiada de 47 jugadas (Evergreen), vista oblicua | 50 (5 inestables, descartadas) | base (`lattice_nueva.npy`) | entrenamiento |
| `20261201_235902` | cobertura v1 (con el fallo de cobertura: muy desbalanceada) | 41 | propia (`lattice_sesion.npy`) | entrenamiento |
| `20261201_22xxxx`, `230948` | pruebas sueltas del script, cámara movida | 0–20 | ninguna | no usar |

- La cámara se movió **entre** las dos sesiones buenas (~20 px, 127 px y 0.6°). Por eso cada una tiene su calibración.
- Hay además un dataset antiguo de la **vista cenital** del 27-nov (fotos de partidas del robot, etiquetas a partir de los registros) en `vision_yolo/dataset/` (85 train / 9 val), generado con `build_dataset.py` + `replay_games.py`.
- `real_nueva/obsoleto_camara_movida/` guarda la primera calibración, ya inválida.

## 6. Herramientas (`vision_yolo/`)

- `capturar_partida.py` (con el entorno del proyecto): saca una foto tras cada cambio y guarda la posición. Solo toma la foto cuando la imagen está quieta.
  - `--guiada`: dicta las 47 jugadas de la partida Evergreen; tú mueves y pulsas Enter. Cambia la luz en las jugadas 17 y 33.
  - `--cobertura [--pasos 40 --mueve 4 --luz_cada 7 --semilla N]`: en cada paso dice qué 4 piezas reubicar para que cada pieza pase por las **9 zonas** del tablero. Usa lo ya visto en `dataset_real/meta.json` para priorizar. Ya está **corregido el fallo** que olvidaba lo cubierto (la sesión 235902 se capturó con la versión con fallo).
  - Comandos: Enter, `atras` (anula el último paso y borra sus fotos), `tablero`, `salir`.
- `build_dataset_real.py --sesion <s1> <s2> --val_luz tenue [--aug 8] [--preview N]`: genera `dataset_real/` con **cajas 3D**: pose de la cámara por PnP con la retícula y los intrínsecos, y cada pieza como cilindro con su altura real. Añade 8 copias por foto con variaciones de luz y reflejos (`aumentos.py`) y tableros vacíos como negativos. `--val_luz ''` manda todo a entrenamiento.
- `train.py --modelo <pesos> --data dataset_real/data.yaml --nombre <run> --epochs 60 --patience 20 --imgsz 1280 --batch 8` (con `venv_yolo`). Unos 12–25 s por época.
- `evaluar_real.py <pesos> [--comparar <pesos2>] [--split val|train|todos] [--solo <sesion>]`: evaluación **pieza a pieza** (emparejado por IoU ≥ 0.3): acierta, tipo errado, color errado, no la ve y fantasmas, por luz y por tipo. Es la métrica honesta; el mAP de Ultralytics engaña con validaciones pequeñas.
- `visor_yolo.py --pesos <pesos> [--puerto 8780]`: visor en vivo con las detecciones (http://127.0.0.1:8780), con casilla para activar el modelo y deslizador de confianza.
- `rejilla_nueva.py`: calibración del tablero vacío (sección 4).
- `probar_real.py`: prueba una foto con posición conocida (orientación fija de la sección 3).
- Del trabajo antiguo de la vista cenital: `build_dataset.py`, `replay_games.py`, `validar_etiquetas.py`, `evaluar.py` .

## 7. Modelos (`vision_yolo/runs/<nombre>/weights/best.pt`)

| Modelo | Entrenado con | Resultado |
|---|---|---|
| `base` | vista cenital del 27-nov (YOLO11s desde COCO) | casi perfecto en su vista; **inútil en la oblicua** (1/12 piezas) |
| `real_v1` | sesión 232200 (luz normal + fuerte), desde `base` | 93.5 % en la luz tenue de la misma sesión, pero **67 %** en la sesión independiente 235902 (sin peones, ~35 %) |
| `real_v2` | sesiones 232200 + 235902 (normal + fuerte), desde `base` | **96.2 %** en la luz tenue de ambas (720 piezas). Optimista: valida con las mismas sesiones |

- Debilidades: reyes, damas, caballo blanco y torres. El modelo aprende **atajos por posición** (p. ej. "pieza blanca en a1 = torre") cuando cada pieza aparece en pocas casillas. La solución es la **cobertura por zonas**, no más épocas.
- En luz tenue las piezas negras se vuelven siluetas y el rey o caballo negro se confunden con peones.
- En la última vista cenital (01:39 del 2-dic), `real_v2` no detectó nada: no se transfiere entre vistas. Hay que entrenar para la **vista definitiva**.

## 8. Próximos pasos recomendados

1. Decidir la **vista definitiva** de la cámara (la que usará el robot). Fijar cámara y tablero.
2. Calibrar (sección 4) y comprobar la orientación con una pieza en una casilla conocida.
3. Sesión de **cobertura** con el script corregido: `capturar_partida.py --cobertura` (~40 pasos, 40–50 min, tres luces).
4. Sesión **independiente de prueba** (otra `--semilla` u otra partida), que **no** se usa para entrenar.
5. Reconstruir el dataset y entrenar `real_v3` (desde `real_v2`, o desde `base` si la vista final es cenital).
6. Medir con `evaluar_real.py ... --solo <sesion_prueba>`. Esa es la cifra que vale.
7. Integrar en la partida: sustituir la ocupación por YOLO en `jugar.py`/`partida.py`, eligiendo la **jugada legal que mejor explica** las detecciones (con las probabilidades), en vez de exigir acertar las 32 piezas.

## 9. Lecciones aprendidas

- Las etiquetas salen de la posición conocida (FEN). No hace falta etiquetar a mano, pero **la retícula debe corresponder a la pose exacta de la cámara** de cada foto.
- En vista oblicua hay que usar **cajas 3D**: el centro de la caja no es el centro de la casilla, y las piezas del fondo pueden quedar cortadas por el borde superior si el encuadre es justo.
- Comprobar siempre la deriva de la cámara antes de entrenar (con 18 discrepancias de 32 en la posición inicial, el problema era la cámara, no el modelo).
- Las cifras con la misma sesión en otra luz sobreestiman el rendimiento. Solo una sesión independiente da la medida real.
