# Flujo directo sin verificaciones (PBVS + IBVS + 6 pasos)

> **Nota (documento fechado, ruta de la feria, 2026-12-02).** Describe el flujo `--vision_hibrida` con PBVS tipo *look-and-move* e IBVS de muñeca y **sin** las comprobaciones de simulación/colisión previas. Las partidas posteriores (2026-12-08) usan `--calibrado --vision_red` (`src/control/mover_calibrado.py` → `src/calibrado/plan_mover.py`), que sí planifica con holguras entre piezas. Las rutas `reports/...` de este texto corresponden a la carpeta de ejecución `src/reports/` (ver `calibration/LEEME.md`).

Documentación de la implementación actual tras eliminar todas las verificaciones de simulación, holgura MuJoCo, puertas de contacto/sujeción, tolerancias de pose y comprobaciones de tablero post-jugada.

## 1. Qué funciona en cada turno del robot

Todas las jugadas del robot (todas las piezas en `reports/centrado/modelo.json`: `pawn`, `knight`, `bishop`, `rook`, `queen`, `king`, avances, capturas hacia `D:L:n`, enroques y capturas al paso, tanto piezas negras como blancas capturadas) usan la misma ruta de **6 pasos + PBVS + IBVS**:

1. **Elección directa de Stockfish** (`control/jugar.py`): Stockfish elige una única jugada y `control/partida.py` (`plan_robot`) genera sus pasos sin simulación previa ni descarte de jugadas.
2. **Espera sin manos** (`control/jugar.py`, `avisar_y_esperar`): espera únicamente a que no haya movimiento de manos sobre el tablero durante 2 s (`--turno_rapido`), sin comparar ocupación ni bloquear por diferencias visuales.
3. **PBVS tipo look-and-move** (`control/campana.py` + `camera_calib/servo_hibrido.py`, `BaseFija`): con el brazo en `PARK` (o `PLAY` en el 2.º paso de una captura), toma una foto de la cámara fija (`fixed_raw.jpg`), va a `PLAY` (`control/ruta.py`) y proyecta la base de la pieza al plano calibrado para sumar el ajuste de preagarre si detecta la base; si no la detecta, sigue con la compensación calibrada sin fallar. (Si se pasa `--servo_hibrido`, también ejecuta el lazo `PBVS` con ArUco sin abortar por discrepancia de encoders).
4. **Paso 1 — Aproximación al hover** (`control/pick_place_real.py`): `giro alto` + `a hover origen` sobre el origen. Si el `extra_hover_mm` inicial no tiene solución IK para los extremos (por ejemplo piezas altas cerca de la base), `planificar_extremos` prueba alturas y `separate_tilts` automáticamente hasta encontrar IK de extremos.
5. **IBVS de muñeca** (`control/pick_place_real.py`, `centrar_hibrido` + `camera_calib/servo_hibrido.py`, `IBVS`):
   - Usa la calibración lateral propia de cada pieza (`reports/centrado/modelo.json`) y su calibración radial (`reports/centrado/modelo_radial.json`); si una pieza no tiene entrada radial activa, usa automáticamente la de `pawn` como respaldo (`radial_respaldo = True`) y recorta `altura_mm` al rango calibrado sin lanzar error.
   - Acepta color `"N"` o `"B"` (para capturar piezas blancas).
   - Si la primera lectura ya está dentro de `1.5 mm`, pasa directo al descenso; en caso contrario corrige hasta 8 iteraciones. Si pierde la detección o agota iteraciones, continúa directamente al descenso sin abortar.
6. **Pasos 2 y 2.1 — Descenso y cierre** (`control/pick_place_real.py`): descenso cartesiano directo a `z_grasp` (`top_z + 26 mm`, sin doble descenso por precarga) y cierre tangencial suave (`GRIP_TQ_CLOSE = 60`, `PRELOAD = 8`).
7. **Pasos 3–5 — Arco continuo** (`control/arco_continuo.py`, `con_arco(..., holgura=None)`): subida vertical, traslado y bajada vertical en un único `ArcoContinuo` hasta `0.5 mm` (`SUELTA`) sobre la casilla destino. El punto de suelta se calcula de forma puramente geométrica (`punto_suelta_geometrico`) y la elevación del pico se toma de `(58, 46, 34) mm` por alcance IK (`_ik_alcanzable`), sin modelo ni colisiones en MuJoCo.
8. **Pasos 5.1 y 6 — Suelta y retorno** (`control/pick_place_real.py` + `control/campana.py`): apertura de suelta (`soltar`), retirada vertical (`retirada`) y vuelta `PLAY -> PARK` (o se queda en `PLAY` con `--queda_en_play` entre los dos pasos de una captura).
9. **Actualización de partida** (`control/jugar.py`): guarda el nuevo FEN/estado y toma una foto fresca (`frame(...)`) como `referencia_turno` para que `--vision_temporal` siga leyendo la siguiente jugada del humano.

---

## 2. Qué verificaciones se eliminaron o desactivaron

| Archivo | Qué había antes | Qué hace ahora |
|---|---|---|
| `control/jugar.py` | `alcanzable()` (`--solo_simular`), `comprobar()`, bucle de descarte de jugadas y `plan_manual` | Eliminados del turno del robot; siempre ejecuta la primera elección de Stockfish |
| `control/jugar.py` | `avisar_y_esperar()` comprobaba diferencias de ocupación (`dif` / `mal`) | Solo espera ausencia de movimiento de manos (`movido`) |
| `control/jugar.py` | `destinos_descarte()` verificaba cada casilla de descarte con cámara fija (`descarte_libre`) | Usa directamente la casilla secuencial `D:L:n` |
| `control/jugar.py` | `verificar_al_aparcar()` y `esperar_tablero()` al inicio y tras cada jugada | Eliminados; al terminar el turno solo captura `frame()` para `referencia_turno` |
| `control/campana.py` | `ver_pieza.py`, `buscar_paralelo()` (hasta 16 simulaciones) y comprobación `"SIMULACION OK"` | Omitidos; ejecuta `pick_place_real.py --go` directamente con configuración base |
| `control/campana.py` | `--vision_hibrida` / `--arco_continuo` restringidos a peón y prohibían `:` en destino | Habilitados para las 6 piezas, ambos colores (`N`/`B`) y destinos de descarte (`D:L:n`) |
| `control/arco_continuo.py` | `HolguraArco` (`mujoco.MjSpec`, cilindros de obstáculos, `mj_geomDistance`, `HOLGURA = 3 mm`, `AgarreSinHolgura`) | Con `holgura=None`, cero MuJoCo y cero comprobación de colisión con obstáculos |
| `control/pick_place_real.py` | `simular_plan()` / `simulate()`, `comprobar_ajuste()`, `revalidar_agarre()`, `FASE revalidación tras IBVS`, chequeo de `holgura.revisar()` cada 3 ticks | Eliminados en ejecución y planificación |
| `control/pick_place_real.py` | Puerta de contacto (`pos < soft_raw - 60`), puerta de sujeción por corriente, tolerancias de pose en `espera_agarre`/`cerrar`/`soltar` | Eliminadas; las etapas concluyen por tiempo/estabilización sin abortar por error de pose |
| `control/pick_place_real.py` | `PBVS` discrepancia `> 10 mm`, `IBVS` aborto por centroide perdido o no convergencia | Continúa al descenso sin abortar |
| `camera_calib/servo_hibrido.py` | `BaseFija.medir` validación por flujo óptico (`calcOpticalFlowPyrLK`); `IBVS` restricción a `pawn` y `Altura fuera de la calibración IBVS` | Flujo óptico eliminado; `IBVS` acepta todas las piezas (respaldo radial de `pawn`) y recorta `altura_mm` |

---

## 3. Qué sí se mantiene activo

- **Guardas eléctricas y de seguridad del lazo** (`control/pick_place_real.py`, `control/ruta.py`, `control/go_park.py`):
  - Supervisión de corriente máxima (`max_current_mA`) y temperatura máxima (`max_temp`) en `guard()`.
  - Guarda de lazo desbocado (`lead_stop_deg`) en tramos cartesianos y recorte a límites articulares físicos (`kin.lo`, `kin.hi`).
  - Espera térmica antes del turno si `shoulder_lift > 48 °C` (`control/jugar.py`).
- **Lectura de la jugada humana** (`control/jugar.py`):
  - `--vision_temporal` (`esperar_jugada` + `CambiosTablero`) sigue detectando cuándo mueve el humano y qué jugada realizó.
  - En partida nueva (sin `--continuar`), `calibrar_colores` calibra `umbral_color.json` si hace falta para distinguir piezas claras/oscuras al leer tus jugadas.

---

## 4. Cómo ejecutar

```bash
cd src
./jugar.sh --turno_rapido --centrado_rapido --vision_hibrida --sin_vaciar --vision_temporal
```

Añade `--continuar` para retomar desde `reports/partida_estado.json`.
