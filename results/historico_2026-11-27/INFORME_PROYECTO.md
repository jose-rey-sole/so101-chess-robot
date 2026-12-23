# Cherry_Bot: brazo SO-101 con gripper Robonine que juega ajedrez físico

Documento base para redactar el informe. Estado al **27 de noviembre de 2026 (≈11:00)**.
Complementa a `RESUMEN_PROYECTO.md` (estado del 26 de noviembre); donde difieran, vale este.

> Cómo leer las cifras: salvo que se diga lo contrario son medidas de este proyecto, con **pocas repeticiones**.
> «Encoders» = error calculado con los sensores de las articulaciones (no ve flexión ni holgura).
> «Cámara» = medido con una cámara (margen aproximado de 1 a 2 mm en la cámara fija).
> Las causas marcadas como «probable» son hipótesis no demostradas.

## 1. Objetivo y alcance

Una persona juega con blancas en un tablero físico y el brazo juega con negras (Stockfish).
El sistema detecta la jugada humana con una cámara, decide, planifica, agarra la pieza, la coloca, verifica y muestra todo en un visor con un gemelo digital.
Requisito académico: incorporar temas del curso, en particular **optimización de trayectorias** y **TV-LQR**.

## 2. Sistema

| Elemento | Descripción |
|---|---|
| Brazo | SO-101 follower, 5 GdL + gripper |
| Gripper | Robonine, cremallera-piñón, dedos paralelos (apertura = 0,8 + 14,4·g mm, g en rad) |
| Servos | Feetech STS3215, solo consignas de posición, 4096 cuentas/vuelta |
| Cámara fija | Redragon, cenital, 1920×1080 (detección de ocupación y medidas) |
| Cámara de muñeca | Arducam 5 MP (centrado lateral antes de agarrar) |
| Tablero | Papel azul/amarillo, casillas **33 × 28 mm**, esquina a1 en (−132, 113) mm |
| Software | Python 3.11, MuJoCo, NumPy, OpenCV, python-chess, Stockfish 14.1 |

El brazo de 5 GdL solo inclina la herramienta en el plano radial: limita el alcance y la altura posible lejos y cerca de la base.

## 3. Arquitectura

```
cámara fija ─► ocupación ─► jugada humana ─► Stockfish (ELO) ─► ¿el brazo llega? (simulación)
                                                                     │
          visor + gemelo MuJoCo ◄── archivos de estado ◄── jugar.py ─┤
                                                                     ▼
   plan (tasks.py) ─► trayectoria optimizada ─► simulación de guardas ─► lazo de control (pick_place_real.py)
                      cámara de muñeca ─► centrado lateral ─┘        puerta de contacto / sujeción
                                                                     ▼
                                              aparcar ─► revisión con cámara ─► comentario del usuario
```

| Archivo | Función |
|---|---|
| `jugar.sh` | Un comando: abre el visor y la partida |
| `control/jugar.py` | Partida automática, avisos, revisión, reintentos, ELO |
| `control/campana.py` | Elige una configuración válida (búsqueda en paralelo, caché) |
| `control/pick_place_real.py` | Ejecución en el robot con guardas |
| `control/tasks.py`, `controller.py`, `so101_kin.py` | Planificador, interpolación mínimo jerk, control cartesiano, cinemática |
| `control/opt_trayectoria.py` | Optimización de trayectorias |
| `control/tvlqr*.py`, `servo_model.py`, `sysid.py` | Identificación, iLQR, TV-LQR |
| `control/ruta.py` | Rutas enseñadas a mano (park ↔ play) |
| `control/calib_radial.py` | Calibración del error delante-atrás |
| `control/revision.py` | Medición automática de cada jugada |
| `control/mapa_lejano.py` | Mapa de alcance en simulación |
| `control/visor/` | Visor web y gemelo digital |
| `camera_calib/` | Calibraciones y visión |

## 4. Calibraciones

| Calibración | Método | Resultado | Archivo | ¿En uso? |
|---|---|---|---|---|
| Ceros de articulaciones | procedimiento LeRobot + pose READY | raw 2048 = pose de referencia | `control/config.yaml`, `anexos/my_follower.json` | sí |
| Cámaras (intrínsecas) | tableros de calibración | `intrinsics_*.yaml` | `camera_calib/` | sí |
| Punta del gripper (14-15 nov) | ChArUco; parches por casilla + afín + proceso gaussiano | 2,3 mm RMS en 8 casillas; validación dejando una fuera 2,4 mm | `reports/phase5_handeye/` | base del mapa |
| Mapa de compensación | ajuste afín sobre las casillas | comp = P0 + P1·x + P2·y | `comp_map.json` | sí |
| Parches recalibrados (26-27 nov) | cámara de muñeca, 12 casillas ×2, ajuste afín | repetibilidad 0,20 mm; error de cámara 1,45→0,97 y 1,18→1,14 mm en dos verificaciones | `comp_destino_vs_recal.json` | sí |
| Cámara fija: rejilla y tablero vacío | 49 esquinas interiores; resta de fondo + color del papel | se repite al empezar cada partida | `lattice_fija_px.npy`, `tablero_vacio.png` | sí |
| Centrado lateral con muñeca (piezas negras) | desfase = f(píxel, altura, posición de la pinza) | residuo de ajuste 0,05–0,14 mm RMS | `reports/centrado/modelo.json` | sí |
| Delante-atrás por casillas | circuito de 12 jugadas ×2 con un peón; ajuste con vuelta 1, validación con vuelta 2 | **incompleta**: 9 de 24 jugadas medidas al cerrar este documento | `reports/calib_radial/` | no (se activa solo si mejora >20 %) |

### 4.1 Centrado lateral
Modelo: `u = u0 + k·(d − e)`, `1/k = a + b·(z_TCP − z_ref(pieza))`, con `e` = desfase de la pieza, `d` = posición de la pinza.
Validación: peón desplazado unos 5,8 mm (cámara fija) → medido 6,9 mm y agarrado; torre desplazada 4,8 mm → medido 5,0 mm y agarrada.
En un caso hacia el otro lado midió 3,1–3,5 mm frente a 4,2–4,7 mm de la cámara fija (corrige de menos).
Limitaciones: una sola altura de calibración salvo el peón; piezas blancas sin calibrar; con una pieza alineada detrás, la silueta se funde y la medida pierde fiabilidad.
**Incidencia del 27 nov (≈10:40), calibración, jugada 10 (f3→e6):** con luz más intensa solo hubo 1 detección de 3, el brazo bajó **sin corregir**, empujó el peón y paró en la puerta de contacto.
Causa: el umbral de oscuridad (V<40) recortaba la silueta del peón. En la foto del fallo la detección parcial desplazaba el centro y daba +1,4 mm frente a +0,3 mm con la silueta completa (explicación probable de las correcciones positivas de 1,3–3,4 mm en esa sesión).
Corrección: umbral V<55 (en 46 fotos de calibración cambia el centro como máximo 0,6 px) y, si no se ve la pieza, el brazo **para arriba** tras varios intentos en vez de bajar sin corregir. Falta confirmarlo en el robot.
Las 9 primeras medidas de esa calibración usaron el umbral anterior: afecta sobre todo a la componente lateral.

## 5. Identificación de servos y ganancias

### 5.1 Modelo por junta
```
e = u(k−retardo) + c0 + c1·τ_gravedad(q) − q ;  e_ef = signo(e)·max(|e| − zona_muerta, 0)
v* = sat(a·e_ef, v_max) ;  v → v* con aceleración ≤ a_max ;  q ← q + v·dt
```
Validación con datos no usados: de 0,2–2,4° RMS (primer orden) a 0,09–0,40°.
Zona muerta con P=16: lift 1,69°, codo 1,29°. Con P=32: 0,62° y 0,51°.
**Conclusión:** el error dominante es zona muerta + caída por gravedad, no un lazo lento (hipótesis inicial descartada).

### 5.2 Ganancias
| Prueba (A-B-A, restaurando) | P=16 | P=32 |
|---|---|---|
| Codo, error en reposo | 1,15° | 0,78° |
| Hombro, error en reposo | 1,89° | 1,22° |
| Movimiento vertical d5, RMS (3 corridas, encoders) | 2,01 mm | **1,40 mm** |
| Idem, p95 | 4,01 mm | 2,51 mm |

Ajuste fino de P/D/I (75 pruebas, una postura): recomendado pan P20, resto P32, D32, I=1 en hombro y codo.
**En el juego se usa I=0** (`g_piezas.json`): I=1 no se probó ante contacto y en el codo aumentó los saltos (48 frente a 15 saltos al quitarlo).
Antes y después de cada jugada se restauran las ganancias originales (16/32/0).

## 6. Control: qué se probó y con qué resultado

| Controlador | Idea | Ventaja | Inconveniente observado |
|---|---|---|---|
| **Actual** | velocidad cartesiana integrando la orden (kp_pos = 8) | simple, estable en robot | zona muerta; guarda de «lazo desbocado» al ir rápido |
| Base | referencia articular adelantada + gravedad + zona muerta + integral recortada | mejor que actual en vertical (P16) | contra un modelo ajustado solo en vertical falla en simulación |
| TV-LQR | referencia iLQR + realimentación lineal variable (Riccati) | mejor en simulación | la ventaja no se trasladó claramente al robot |
| Híbrido | TV-LQR en movimiento, actual en pausas | bueno en simulación | **detenido por vibración** en el robot (stick-slip del hombro) |
| TV-LQR suave | añade penalización de aceleración/jerk | órdenes más suaves en simulación | en robot no fue más suave |

### 6.1 Resultados en robot
| Experimento | Métrica | Comparación |
|---|---|---|
| d3→d5, P16, 4+4 (encoders) | RMS / p95 | Base **1,40 / 2,44** · TV-LQR 1,83 / 3,39 mm |
| d5 vertical, P16, 4+4 | RMS / p95 | Actual 2,09 / 4,43 · **Base 1,32 / 2,66** mm |
| d5 vertical, ganancias ajustadas, 3+3 | RMS / p95 | Actual 1,39 / 2,46 · TV-LQR **1,19 / 2,18**; al soltar: 0,53 vs 1,26 mm |
| 6 casillas, ganancias ajustadas (cámara) | medio | Actual 0,97 mm (4 casillas comunes: 1,00) · Híbrido 1,24 (parado) |
| 6 casillas ×2, TV-LQR suave (cámara) | medio | Actual 0,62 y 1,03 · TV-LQR 0,94 y 0,80 → **empate** |
| Idem, aceleración de la orden / medida | | 0,038 / 0,109 vs 0,043 / 0,113 → no más suave |

**Decisión:** el juego usa el controlador **actual**, con espera de asentamiento.
**Justificación:** TV-LQR no superó de forma consistente al actual y añadió riesgo (peor suelta, vibración en la variante híbrida); un error cercano a 1 mm parece limitado por zona muerta, holgura y mecánica (probable).
TV-LQR está **implementado y evaluado**, pero **no integrado en la partida**. MPC no se implementó.

## 7. Optimización de trayectorias

- **Transcripción directa** como programa cuadrático sobre el camino cartesiano: minimiza jerk y aceleración, con pasillos verticales en despegue y suelta, límite de velocidad articular y «meseta» alta (hasta 120 mm) en trayectos largos.
- **En uso en el juego** para el traslado con pieza.
- No incluye la dinámica del robot ni restricciones de colisión (limitación importante). Colocación directa: no implementada.

| Comparación (6 casillas) | Optimizada | Sin optimizar |
|---|---|---|
| Duración del recorrido | 52 s | 59 s (−12 %) |
| Error de cámara | 0,92 mm (2 recorridos) | 0,77 mm (3 recorridos) |
| Aceleración medida | 0,116 | 0,109 |

Es más rápida; **no se demostró** que sea más precisa ni más suave. Un factor de tiempo más agresivo (0,65) lo rechazó la simulación.

**Ajuste del 27 nov:** se exigían 3 mm de precisión de cinemática inversa también en el aire y se descartaban trayectorias por décimas; ahora 7 mm en la parte central y 3 mm en subidas y bajadas.

### 7.1 Alcance y altura (simulación, 96 casos: filas 1-2, avanzando 3 filas)
Altura estimada de la base de la pieza durante el traslado (optimista: no descuenta inclinación):

| Origen | Inclinación | Base sobre el tablero | Supera |
|---|---|---|---|
| a1, h1 | 24–25° | 22–30 mm | ninguna pieza (peón 39 mm) |
| b1, g1 | 24° | 42–48 mm | peón, a veces torre |
| c1–f1 | 22–24° | 46–57 mm | peón, torre; otras según el caso |
| fila 2 | 18–23° | 54–70 mm | peón, torre, caballo; resto según el caso |

Alturas de piezas (mm): peón 39, torre 44, caballo 52, alfil 54,5, dama 55, rey 63,5.
Explica golpes observados (h1→h4 y e8→f7). Datos: `reports/mapa_lejano/mapa.json`.
Un cálculo aparte del modelo indica que, si la inclinación puede variar con la altura, se alcanzan 90–110 mm en filas 2, 3, 6 y 7, pero solo 30 mm en a1/h1.

## 8. Percepción

- **Ocupación:** diferencia con la foto del tablero vacío + comprobación de que la casilla «se vea como papel» (evita falsas piezas por sombras o referencia desfasada).
- **Jugada humana:** jugada legal cuya ocupación encaja; modo automático sin teclado.
- Problemas hallados y resueltos: la exposición de la cámara fija mostraba 600 pero no se aplicaba al sensor (imagen oscura); la cámara se desconectó del USB en plena partida; casillas claras pálidas con mucha luz rompían la búsqueda de esquinas.
- Sensible a la iluminación: es la principal fuente de incidencias.

## 9. Resultados de las partidas reales

Revisión automática de 3 partidas del 27 nov (`reports/partidas/*/revision.jsonl`):

| Medida | Resultado |
|---|---|
| Jugadas del robot revisadas | 37 (35 completadas) |
| Pasos con dato de agarre | 43, ninguno registrado «sin pieza» |
| Posición final, de lado (31 medidas) | media abs. **0,79** · RMS 0,93 · máx 2,1 mm |
| Posición final, delante-atrás | media abs. **1,85** · RMS 2,42 · máx 7,0 mm |
| Corrección lateral con cámara (25) | media abs. 1,23 · máx 6,0 mm |
| Avisos de piezas vecinas movidas | 15 |

Notas: las medidas con calidad baja o mayores de 9 mm se excluyen; alguna línea corresponde a jugadas no ejecutadas.

**Observaciones repetidas del usuario** (texto completo en cada `observaciones.csv`):
1. Cerca del robot agarra demasiado atrás/en diagonal (turnos 10, 16, 20, 22, 26).
2. Pausas y recolocaciones tras cerrar o soltar (2, 4, 18, 24, 30).
3. Golpes a vecinas por poca altura o dedos muy cerca (36, 40).
4. El acercamiento baja mientras se desplaza.

Ajuste con esos datos: un modelo de error delante-atrás **no mejoró** en validación (1,82→1,83 mm), por eso se diseñó la calibración controlada.

### 9.1 Pruebas puntuales de agarre
- Seis tipos de pieza negra validados de d4 a d5; caballo b8→c6; captura c5→descarte + f8→c5.
- Torre: con apertura +4 mm (pieza original) la tiró dos veces; tras adelgazarla, 26,6 mm entre pads funcionó; reducir a 22,5 mm hizo que un dedo la pisara y saliera disparada (decisión errónea, revertida).
- Dama en d5 detrás de la torre en d4: roce leve en dos intentos (la simulación daba margen ≈ 0 mm).

## 10. Velocidad
Mediana de 30 movimientos: 44 s de inicio a fin (34 s moviendo, ~12 s de pausas).
Se probó un modo «ágil» (menos esperas, tramos más rápidos): una prueba bajó a 28,9 s, pero en partida hubo una parada por «lazo desbocado» (probablemente por acelerar un descenso) y se **desactivó**.

## 11. Rutas enseñadas (park ↔ play)
`control/ruta.py` graba los encoders mientras se mueve el brazo a mano, suaviza y reproduce con mínimo jerk (≤0,4 rad/s).
La ruta grabada terminaba demasiado baja (44 mm). Versión usada, `park_play_alto`: subir → girar → acomodar; garra nunca por debajo de 103 mm (132 mm al girar), 15,7 s.
Ejecutada en el robot en ambos sentidos. Al llegar, el codo cede ~38 cuentas (≈12 mm de altura con las ganancias originales).
**No está integrada** en el juego ni en las calibraciones.

## 12. Visor e interfaz

- Base: frontend de un compañero (`control/visor/`, solo librería estándar + python-chess), con modo simulado.
- **Modo en vivo** (`real.py`): solo lee archivos y cámaras; no abre el puerto serie ni mueve el brazo. Lo único que escribe es nombre y ELO (`reports/config_partida.json`).
- Tablero = lo que ve la cámara (ocupación y color); el tipo de pieza sale de la partida; las no identificadas se avisan.
- Cámaras en vivo, estado, jugadas, tiempos y errores por jugada, revisión y configuración, PGN.
- Nombre y ELO al abrir; ELO 1350–2850 aplicado antes de cada jugada del robot. Robot: **Cherry_Bot**.
- Limitaciones: corriente no disponible en vivo; temperatura = última al aparcar; el aparcado no publica posición.

### 12.1 Gemelo digital (`gemelo.py`)
Renderiza con MuJoCo (sin física) el modelo del robot sobre el tablero real, con piezas y casillas de la jugada resaltadas.
Articulaciones desde los registros de encoders durante el movimiento y las rutas; en reposo muestra park, rotulado «no medida».
El modelo se exportó de Fusion 360 (`fusion_export/`, `tools/build_model.py`); la cinemática reproduce el TCP de Fusion.

## 13. Seguridad
Simulación obligatoria antes de mover; guardas de corriente, temperatura (con confirmación: el bus da lecturas falsas, p. ej. 150 °C), seguimiento y contacto; ante fallo el brazo sostiene sin abrir el gripper; velocidad limitada; una persona junto a la alimentación. Aparcar desde una pose baja puede barrer piezas: primero subir en vertical.

## 14. Conclusiones
1. Se logró jugar partidas reales largas (hasta ~20 turnos del robot) con detección automática, capturas y verificación, **con intervenciones humanas ocasionales**.
2. La precisión lateral es buena (<1 mm de media) gracias al centrado con la cámara; la **delante-atrás** (~1,9 mm, picos de 7 mm) es el principal error.
3. Subir P redujo claramente el error de seguimiento; fue la mejora de control con más efecto medido.
4. Los controladores avanzados ganaron en simulación y **no** de forma consistente en el robot: el modelo no captura holgura, fricción ni variación entre corridas.
5. Muchos fallos prácticos vienen de **geometría y visión** (alcance, alturas, iluminación) más que del controlador.
6. La simulación predijo bien varios problemas (alturas bajas, casillas inalcanzables, roce con la dama).

## 15. Limitaciones y trabajo pendiente
- Terminar y validar la calibración delante-atrás; confirmar en el robot la corrección del centrado.
- Restricciones de colisión y altura en la trayectoria; acercamiento vertical; integrar `play`.
- Casillas lejanas de las esquinas: límite mecánico (valorar mover el tablero).
- Integrar TV-LQR como opción y comparar en partida; reidentificar el hombro con I=0.
- Colocación directa (Hermite-Simpson) con el modelo de servos; MPC como comparación.
- Calibrar piezas blancas; contacto con I>0.
- Pocas repeticiones y pocas posturas en la mayoría de experimentos: no hay intervalos de confianza.
- Cambios recientes **sin prueba completa en partida**: manejo de fallos sin jugada manual, elección de jugadas alcanzables, ELO, `jugar.sh`.

## 16. Cómo ejecutar
```bash
cd SO101_Robonine_MuJoCo
./jugar.sh                       # partida + visor (mueve el robot)
./jugar.sh --continuar
./py.sh control/visor/servidor.py --simulado --abrir      # visor sin hardware
./py.sh control/tvlqr.py                                  # comparación simulada de controladores
./py.sh control/ruta.py ver park_play_alto                # comprueba una ruta sin mover
./py.sh control/calib_radial.py simular                   # sin mover
./py.sh control/calib_radial.py medir                     # MUEVE el robot
```
En otro equipo: crear un entorno Python 3.11 con `requirements.txt` (más `opencv-contrib-python`, `python-chess`) y ajustar la ruta del intérprete en `py.sh`. Stockfish en `/usr/games/stockfish`.

## 17. Dónde está la evidencia (dentro de `SO101_Robonine_MuJoCo/`)
| Tema | Ruta |
|---|---|
| Modelos de servo | `reports/tvlqr/servo_model*.json` |
| Corridas de controladores y de P | `reports/tvlqr/runs/` |
| Ajuste de ganancias | `reports/precision/tuning/` |
| Comparaciones por casillas (cámara) | `reports/precision/visitas/` (tabla en `RESULTADOS_VISITAS.md`) |
| Centrado | `reports/centrado/` |
| Calibración delante-atrás | `reports/calib_radial/medidas.csv` |
| Partidas, revisiones y comentarios | `reports/partidas/` |
| Mapa de alcance | `reports/mapa_lejano/` |
| Rutas | `reports/rutas/` |
| Registro de movimientos | `reports/campana_log.txt`, `control/reports/phase2/` |
| Figuras para el informe | `../figuras/` |
