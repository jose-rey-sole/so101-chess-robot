# Cherry_Bot: resultados, conclusiones y mejoras

SO-101 con gripper Robonine que juega ajedrez físico. Estado al **27 de noviembre de 2026, ≈12:40**.
El detalle técnico está en `INFORME_PROYECTO.md`; **donde difieran, vale este documento** (incluye lo hecho después de las 11:00).

## 0. Estado general, en una frase

**El sistema puede jugar partidas reales, pero de manera esporádica comete errores: a veces tumba o desplaza piezas, se detiene o necesita ayuda humana.** No es todavía un sistema autónomo y confiable.

| Capacidad | Estado |
|---|---|
| Detectar la jugada humana con la cámara | funciona; sensible a la luz |
| Elegir respuesta (Stockfish, ELO 1350–2850) | funciona |
| Agarrar, mover, capturar, enrocar (planificación) | funciona en la mayoría de los casos |
| Jugar una partida larga sin intervención | **no garantizado** |
| No tumbar ni desplazar piezas | **no garantizado** |
| Visor en vivo con gemelo digital MuJoCo | funciona |

## 1. Resultados en partidas reales

Revisión automática de 4 partidas del 27 de noviembre (38 jugadas del robot):

| Medida | Resultado |
|---|---|
| Jugadas completadas | 35 de 38 |
| Pasos con dato de agarre | 43, ninguno registrado sin pieza |
| Error final de lado (31 medidas) | media abs. 0,79 mm · RMS 0,93 · máx. 2,1 |
| Error final delante-atrás | media abs. 1,85 mm · RMS 2,42 · máx. 7,0 |
| Jugadas con alguna vecina movida | 11 de 38 (15 avisos, 5 de pieza caída o girada) |

Salvedades: se excluyen medidas de baja calidad o mayores de 9 mm; los avisos de vecinas son automáticos y pueden incluir falsos positivos. Estas partidas son **anteriores** al centrado delante-atrás y a las rutas `play`/`park`.

### Fallos observados
| Fallo | Causa | Estado |
|---|---|---|
| Golpes a vecinas | la pieza viaja baja (filas 1, 2, 8) o los dedos pasan muy cerca | **abierto** |
| Agarre atrás, pieza que gira | error delante-atrás sin corregir | corregido **solo en el peón** |
| Casillas o descartes inalcanzables | límite geométrico y tolerancia excesiva | mitigado (elige jugada alcanzable y prueba otro descarte) |
| Parada por «lazo desbocado» | se aceleró un descenso | revertido |
| Piezas no detectadas o fantasmas | cambios de luz, exposición, desconexión | mitigado, **recurrente** |
| Paradas por falta de imagen de muñeca | cable/conector USB (13 cortes desde 11:30, error -71) | **abierto (físico)**; ahora espera 15 s |
| Torre disparada | apertura reducida por error | revertido |

## 2. Control: qué se probó

| Experimento | Resultado |
|---|---|
| P=16 → P=32 (d5 vertical, 3 corridas) | RMS 2,01 → **1,40 mm**; p95 4,01 → 2,51 |
| d3→d5, P16, 4+4 | Base **1,40** vs TV-LQR 1,83 mm RMS |
| d5 vertical, P16, 4+4 | Actual 2,09 vs Base **1,32** |
| d5 vertical, ganancias ajustadas, 3+3 | Actual 1,39 vs TV-LQR **1,19**; al soltar 0,53 vs 1,26 |
| 6 casillas ×2, TV-LQR suave (cámara) | Actual 0,62 y 1,03 vs TV-LQR 0,94 y 0,80: **empate** |
| Híbrido TV-LQR + actual | **parado por vibración** |
| Trayectoria optimizada vs sin optimizar | 52 s vs 59 s; precisión sin mejora demostrada (0,92 vs 0,77 mm) |

**En el juego:** controlador actual + trayectoria optimizada (opción «sin optimizar» seleccionable en el visor). TV-LQR y Base **no están integrados** en la partida. MPC no se implementó.

## 3. Percepción y corrección visual

El sistema usa **corrección visual basada en posición, de una sola medida antes del agarre**. No es servo visual en lazo cerrado.

| Prueba (peón negro, d4→d5) | Descentrado inicial | Medido por la muñeca | Final |
|---|---|---|---|
| Hacia el robot | 4,3 mm | 4,2 | 1,5 delante-atrás, 0,1 lado |
| Hacia las blancas | 5,3 mm | 5,1 | 1,8, 0,2 lado |
| Centrado rápido, pieza centrada | 0,3 mm | 0,3 | 0,6, 0,9 lado |

- Ajuste delante-atrás del peón: error máximo 0,19 mm (84 mm de altura) y 0,15 mm (68 mm) sobre sus propias fotos.
- De lado, muñeca y cámara fija difirieron hasta ≈1,3 mm.
- En las dos primeras pruebas el peón quedó 1,5–1,8 mm hacia las blancas: posible desfase fijo al soltar (**2 muestras, no aplicado**).
- Otras piezas negras: centrado de lado (calibrado antes de mover el montaje); delante-atrás **pendiente** (`camera_calib/calib_todas.py`, simulado, sin ejecutar). Blancas sin calibrar.
- IBVS: **solo en simulación** (`Camara/`): 20/20 aciertos frente a 6/20 sin él, con calibración perfecta.

### Calibración fija delante-atrás por casillas (descartada)
16 medidas: validación 2,05 → 1,72 mm (16 %, por debajo del 20 % exigido); repetibilidad entre vueltas **1,31 mm**. Conclusión: una corrección fija por casilla no basta; hay que medir en cada agarre.

## 4. Tiempos

Medianas de 17 turnos (configuración anterior), en segundos:

| Fase | 1 movimiento | Captura |
|---|---|---|
| Motor y comprobación | 0,5 | 1 |
| Cuenta atrás | 8 | 8 |
| Arranque hasta primer movimiento | 11 | 9 |
| Brazo en movimiento | 41 | 103 |
| Aparcar y revisar | 18,5 | 19 |
| Verificar tablero | 5 | 4 |
| **Total** | **85** | **144** |

| Mejora | Medido |
|---|---|
| Centrado rápido | 7,1–8,0 s → 5,8 s (**una** prueba) |
| Ruta park↔play a 1,5 rad/s | 15,7 s → ≈5 s por tramo (2 ciclos sin fallos) |
| Alcance de jugada nueva | 4,8 s, solapado con la cuenta atrás (`--turno_rapido`) |
| Tiempo total por turno con todo activado | **sin medir** en una partida completa |

## 5. Recorrido actual de un movimiento
```
park → play (ruta enseñada a mano, ≥103 mm) → sobre la pieza → medir con la muñeca →
bajar → agarrar → trasladar (trayectoria optimizada) → soltar → play → park
```
Validado en calibración. **Dentro de la partida está activado pero sin una partida completa que lo valide.**

## 6. Visor
En vivo (solo lectura del robot y las cámaras): tablero según la cámara, jugadas, cámaras, gemelo digital MuJoCo, tiempos y errores, nombre del jugador, ELO y control de la siguiente jugada. Un comando: `./jugar.sh`.

## 7. Conclusiones
1. Integrar un ajedrez físico de principio a fin es posible con este hardware de bajo coste, pero **la fiabilidad es el problema principal**, más que la precisión media.
2. La mejora de control con más efecto medido fue **subir la ganancia P**; la mejora de agarre con más efecto fue la **corrección visual**.
3. Los controladores avanzados ganaron en simulación y **no de forma consistente en el robot**; el modelo no recoge zona muerta, holgura ni variación entre corridas.
4. Muchos fallos son **físicos o de percepción**: alcance, alturas, iluminación y cable USB.
5. La simulación anticipó problemas útiles (casillas inalcanzables, alturas insuficientes, roces).
6. Cambiar la velocidad sin volver a validar causó paradas: cada cambio debe medirse por separado.
7. La mayoría de experimentos tiene **pocas repeticiones**: las cifras indican tendencias, no garantías.

## 8. Mejoras propuestas (no implementadas salvo que se indique)

### 8.1 TV-LQR ajustado + IBVS
Idea: usar cada técnica donde aporta.

| Tramo | Controlador propuesto |
|---|---|
| Rutas y traslado con pieza | **TV-LQR** sobre la trayectoria optimizada |
| Aproximación final al agarre y a la suelta | **IBVS**: la cámara de muñeca dentro del lazo |
| Cierre y apertura | brazo quieto |

Pasos y criterio de aceptación:
1. Reidentificar el hombro con las ganancias del juego (I=0) y ajustar Q, R (optimización bayesiana opcional).
2. TV-LQR solo en el traslado, comparado con «actual» en las mismas jugadas: RMS, p95, aceleración, tiempo. Aceptar solo si mejora sin vibrar.
3. Servo visual **iterativo** (medir-corregir-medir) como paso intermedio (estimado 1–2 h).
4. IBVS en el robot (estimado 1–2 días, incierto): matriz de interacción, profundidad, pérdida de la pieza de vista, zona muerta de los servos.
5. Comparar: una medida · iterativo · IBVS.

Riesgos: el híbrido anterior vibró; la pieza puede quedar tapada cerca del agarre; el brazo de 5 GdL limita el movimiento de la cámara; **no está demostrado que mejore la precisión**.

### 8.2 Contra los golpes (prioridad alta)
- Restricciones de **colisión y altura** en la optimización de trayectorias, con las piezas del tablero como obstáculos.
- Acercamiento y retirada estrictamente verticales; columnas precalculadas por casilla.
- No ejecutar jugadas que no pasen con margen; buscar otra.
- Estudiar mover el tablero para alejar las casillas de las esquinas de los límites.
- Dedos más finos.

### 8.3 Precisión
- Calibrar delante-atrás todas las piezas negras y las blancas.
- Corregir el desfase fijo al soltar tras confirmarlo con más muestras.
- Verificar y corregir el destino con la cámara.
- Calibración cinemática con flexión; compensar zona muerta; llegar siempre desde el mismo lado.

### 8.4 Control (temas del curso)
- Colocación directa (Hermite-Simpson) con el modelo de los servos, frente a la transcripción actual.
- MPC con límites articulares y de velocidad.
- Control por aprendizaje iterativo (ganancia esperada limitada: ≈50 % del error es repetible).
- Anti-windup y control de contacto antes de usar integral en los servos.

### 8.5 Robustez y velocidad
- Cable USB reforzado o nuevo; puertos separados; reconexión automática probada.
- Iluminación fija y exposición automática controlada.
- Un solo proceso por turno con el brazo ya conectado.
- Recuperación automática de errores por la ruta `play` (hoy, tras un error se usa el camino antiguo).
- Registro automático de tasa de éxito por tipo de pieza y casilla (mínimo 20 repeticiones).

## 9. Qué no se debe afirmar en el informe
- Que juega partidas completas sin errores.
- Que usa TV-LQR, MPC o servo visual en lazo cerrado durante la partida.
- Que la trayectoria optimizada mejora la precisión.
- Que el sistema está validado para todas las piezas y casillas.

## 10. Evidencia
`SO101_Robonine_MuJoCo/reports/`: `partidas/` (revisiones y comentarios), `tvlqr/`, `precision/`, `centrado/`, `calib_radial/`, `mapa_lejano/`, `rutas/`, `campana_log.txt`. Figuras en `figuras/`.
