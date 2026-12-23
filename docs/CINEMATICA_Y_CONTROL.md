# Cinemática inversa y control en lazo cerrado — SO-101 + gripper Robonine

Guía de cinemática y control (Linux). Todo lo que aquí se afirma como «verificado» se probó en simulación con este mismo paquete;
lo que depende del robot físico está marcado como **[VERIFICAR]**.

---

## 1. Marco de referencia y convenciones (heredadas de Fusion)

* **Mundo = marco de Fusion**, metros en MuJoCo (mm en Fusion): origen en el eje del hombro (`shoulder_pan`) a nivel del tablón (z = 0),
  **+X derecha, +Y hacia el tablero (frente del robot), +Z arriba**. El tablero tiene su esquina `a1` en (−120, +90) mm,
  casillas de 30 mm, cara superior en z = 10 mm. La base está atornillada al tablón (18 mm, por debajo de z = 0).
* **Pose cero de Fusion = `qpos = 0` en MuJoCo**: brazo **plegado** (brazo superior hacia atrás, antebrazo hacia delante, gripper abierto).
  Es el extremo de los rangos de `shoulder_lift` y `elbow_flex`. La pose `ready` (keyframe) es: pan 0, lift +90°, elbow −90°,
  muñeca 0 → brazo superior vertical, antebrazo horizontal (parecida a la posición «centro del rango» de LeRobot).
* Cada eslabón tiene su frame con **origen en su eje de junta y ejes paralelos al mundo en la pose cero**, así `pos` de cada `<body>` es
  simplemente la diferencia entre orígenes de junta de Fusion y los ejes MJCF son los vectores de eje de Fusion.

### Tabla de juntas (de `fusion_export/joints_and_params.json`)

| Junta (MJCF) | Origen en pose cero [mm] | Eje MJCF | Rango [rad] | Rango [°] |
|---|---|---|---|---|
| `shoulder_pan`  | (0, 0, 64.8) | (0, 0, −1) | −1.9199 … 1.9199 | −110 … 110 |
| `shoulder_lift` | (18.28, 30.40, 119.0) | (−1, 0, 0) | −0.1941 … 3.2965 | −11.1 … 188.9 |
| `elbow_flex`    | (18.28, −81.60, 149.2) | (−1, 0, 0) | −3.2667 … 0.1133 | −187.2 … 6.5 |
| `wrist_flex`    | (18.28, 53.39, 150.96) | (−1, 0.0001, 0.0087) | −1.6340 … 1.6821 | −93.6 … 96.4 |
| `wrist_roll`    | (−7.06, 111.46, 151.69) | (0, −0.99995, 0.0100) | −2.7471 … 2.8379 | −157.4 … 162.6 |
| `gripper` (piñón) | (−7.06, 167.01, 151.13) | (0, 0.99995, −0.0100) | 0 … 5.5554 | 0 … 318 |
| `jaw_1/2_slide` (acopladas al piñón) | – | ∓X | 0 … 40 mm cada dedo | – |

* **Sentido positivo** (verificado moviendo cada junta en Fusion): para pan/lift/elbow/flex el eslabón hijo gira `+q` alrededor del eje (regla de la mano derecha).
  Para `wrist_roll` Fusion tiene el hijo como «occurrence two», por eso el eje MJCF es **el opuesto** al de Fusion.
* **Gripper**: `q = 0` **cerrado** (0.8 mm entre pads), `q = 5.555` rad **abierto** (80.8 mm). El piñón (m0.8, 18 dientes, radio primitivo 7.2 mm) mueve cada dedo `7.2 mm/rad`
  (40 mm de recorrido por dedo = 5.555 rad). En Fusion la pose cero es *abierta*; en MJCF se usa `ref` para que `q = 0` sea cerrado. La restricción cremallera-piñón es un `equality joint` blando; **se manda solo el piñón** (un servo, id 6).
* **Eslabones** (de los orígenes): brazo superior **116.0 mm**, antebrazo **135.0 mm** (coinciden con el SO-101 estándar), muñeca-flex→roll 63.4 mm, roll→TCP 117.6 mm.
* **Desfase lateral**: el eje del gripper (`wrist_roll`) está en **x = −7.06 mm** mientras el plano del brazo (pan) está en x = 0. Es un desfase constante que la IK numérica
  absorbe sola (una IK analítica «de libro» lo ignoraría y fallaría ~7 mm). **[VERIFICAR]** que tu robot real tiene ese desfase (el CAD dice que sí).
* Los ejes tienen inclinaciones de CAD de ~0.57° (p. ej. wrist_flex 0.0087). Se conservaron; por eso la aproximación «vertical» exacta no existe (error ≤ 0.6°).
* **TCP** (`site tcp`): centro de los pads (x = −7.06, y = 229.1, z = 150.5 mm en pose cero). Eje **z = aproximación** (hacia donde apuntan los dedos), **x = eje de cierre**, y = z × x.
  `tip` es la punta de los pads (15 mm más adelante).

---

## 2. Cinemática inversa (`control/so101_kin.py`)

### Planteamiento
El brazo tiene **5 GDL** (pan, lift, elbow, flex, roll) y el gripper no cuenta. Con 5 GDL **no se puede imponer una pose 6D**. La tarea típica (pick & place de piezas) pide:

* **posición del TCP** (3) + **dirección de aproximación** (2: el eje z del TCP apunta a `z_des`) = 5 restricciones, y
* el **giro sobre el eje de aproximación** (orientación de los dedos respecto a la pieza/tablero) se resuelve con `wrist_roll` como objetivo blando (`w_roll`).

Pan+lift+elbow+flex (4 GDL) fijan posición (3) + cabeceo de la aproximación (1); el azimut de la aproximación lo fija el pan. Por eso para «vertical» el azimut no importa.

### Algoritmo: mínimos cuadrados amortiguados (DLS, Levenberg–Marquardt) con jacobiano de MuJoCo
En cada iteración, con `e_p = p_des − p`, `e_a = z_t × z_des` (proyectado ⟂ z_t, pues el giro sobre z_t es libre), `e_r` = ángulo de roll (módulo π porque el gripper es simétrico):

```
J = [ w_p·Jp ; w_a·(I − z_t z_tᵀ)·Jr ; w_r·z_tᵀ·Jr ]      e = [ w_p·e_p ; w_a·(I − z_t z_tᵀ)·e_a ; w_r·e_r ]
Δq = (JᵀJ + λ² I)⁻¹ Jᵀ e          q ← clip(q + Δq, lo + margen, hi − margen)
```
Parámetros en `control/config.yaml → control.ik` (λ=0.02, w_p=1, w_a=0.4, w_r=0.15, tolerancias 0.5 mm / 0.02 rad).
`jac()` usa `mujoco.mj_jacSite` sobre el **mismo MJCF** → la IK es consistente con la simulación.

```python
from so101_kin import SO101Kin
kin = SO101Kin()
q, info = kin.ik_multi([0.015, 0.195, 0.0315], z_des=(0, 0, -1), x_des=(1, 0, 0))   # e4, agarre vertical
p, R = kin.fk(q)
```
* `ik_multi` prueba varios arranques (la q actual, `ready`, aleatorios) y devuelve la solución convergida más cercana a la actual → evita saltar de rama.
* `margin` (rad) mantiene las juntas alejadas de los topes; `ik_auto_tilt` aumenta la inclinación de la pinza hasta que hay solución.

### Espacio de trabajo real (importante)
Con la pinza **vertical**, el TCP solo alcanza aproximadamente **y ≈ 80 … 260 mm** (a x≈0, z≈12–30 mm). Esto concuerda con los parámetros de tu Fusion
(`reach90_min/max` = 55 … 273.5 mm de punta; `reach_min_practical` = 80 mm). Consecuencias:

* **Filas 6–8 (lejos de la base)** solo se alcanzan **inclinando la pinza** hacia afuera (10–30°). Filas 1–5 se alcanzan casi verticales.
* **Cerca de la base (filas 1–2)** la *altura de aproximación* está limitada por el tope de `wrist_flex` (96.4°): con pinza vertical el TCP no sube más de ~60 mm,
  así que una pieza alta no se puede rodear por arriba (ver `reach_report.py`). El planificador elige **una inclinación única** para agarre + aproximación + suelta
  (la mínima que da IK factible con margen de 0.08 rad) y falla con un error claro si no existe.
* El desfase lateral hace que la región alcanzable sea **ligeramente asimétrica** respecto a x = 0 (despreciable, ~7 mm).

Resultado de `python control/reach_report.py` (inclinación mínima en grados; `--` = no se puede top-down):

```text
=== pawn (alto 39 mm) — inclinacion minima [deg] para agarrar+aproximar ===
      a    b    c    d    e    f    g    h
8    --   20   20   20   20   20   20   25
7    --   15   15   15   15   15   15   20
6    15   10   10   10   10   10   15   20
5    10   10    5    5    5    5   15   20
4     5    5    5    5    5    5   15   15
3     5    5    5    5    5   10   15   15
2     5    5    5    5    5   10   15   15
1     5   --   --   --   --   --   --   15

=== king (alto 64 mm) — inclinacion minima [deg] para agarrar+aproximar ===
      a    b    c    d    e    f    g    h
8    --   --   --   20   20   25   25   25
7    --   --   --   20   20   20   20   20
6    15   15   15   15   15   15   15   20
5    15   --   --   15   15   15   15   20
4    --   10   10   10   10   10   15   15
3    --   --   --   --   --   15   15   15
2    --   --   --   --   --   --   --   15
1    --   --   --   --   --   --   --   --
```

(Conservador: usa 3 reinicios aleatorios por pose, así que algún `--` aislado puede ser un fallo del IK local y no un límite físico. Las alturas: pieza = 39 mm peón, 64 mm rey.)

### Comprobaciones analíticas útiles (para depurar)
* Radio horizontal del TCP r = √(x²+y²). **Pan ≈ atan2(x, y) + asin(d / r)**, con d = 7.06 mm (el eje del gripper está a la izquierda del plano del brazo; pan positivo gira hacia +X). Ej. e4 (15, 195): 4.4° + 2.1° = 6.5° (la IK da 6.9°).
* Plano (lift, elbow, flex): dos eslabones de 116.0 y 135.0 mm más la muñeca (63.4 + 117.6 mm hasta el TCP, con 1.6 mm de excentricidad). Sirve de semilla analítica si algún día quieres IK cerrada.

---

## 3. Control en lazo cerrado (`control/controller.py`)

### Capas (iguales en simulación y en robot real)
```
tasks.py  ──► segmentos cartesianos (min-jerk) ──► ClosedLoopController.step() ──► q_cmd ──► RobotIO.write_q()
   ▲                                                   ▲   ▲                                   │
   │                                         q_meas (encoders)   p_TCP externo (cámara, opcional)   ▼
 board/pieza                                           └───────────────  robot_io.py  ◄── servos STS3215 (PID de posición interno)
```
1. **Lazo interno (servo)**: el STS3215 solo acepta *posición objetivo* y cierra su propio PID. No lo reemplazamos; en MuJoCo se modela con actuadores `position` (kp 60, kv 2.5, ±1.9 N·m).
2. **Supervisor articular** (`LeRobotIO.write_q`): limita velocidad y paso por ciclo (`max_joint_speed_rad_s`, `max_step_rad`). En sim no hace falta.
3. **Lazo cartesiano** (`ClosedLoopController`): *resolved-rate* con realimentación e **integral sobre el comando**:

```
e_p = p_ref − p_medido            e_a = z_t × z_ref        (p_medido = FK(q_enc)  ó  estimación externa)
v   = v_ref + K_p·e_p   (saturada a max_cart_speed)         ω = K_o·e_a
Δq  = (JᵀJ + λ²I)⁻¹ Jᵀ [v ; w_a·ω ; w_r·K_o·e_r]
q_cmd ← clip( q_cmd + Δq·dt ,  q_meas ± 0.35 rad,  límites ± 0.03 rad )
```
   Integrar sobre `q_cmd` (no `q_meas + Δq`) es lo que elimina el error estático por **gravedad/holgura** (el servo se queda corto y el integrador empuja más). El recorte a `q_meas ± 0.35` es el anti-windup.
4. **Lazo externo (visión)**: si pasas `ee_pos_meas` (posición real del TCP vista por una cámara), el error se calcula con *eso* y no con la FK. **Es lo único que corrige errores de calibración**,
   porque los encoders solo dicen en qué ángulo cree estar cada servo. Ver `control/vision_hook.py` (interfaz `TcpEstimator`; implementa ArUco en la pinza + los 8 marcadores del tablero).

### Qué demuestra `sim_demo.py` (pick & place e2→e4, `--miscal_deg 2` = ±2° de cero mal calibrado, invisible a los encoders)

| Modo | Error final de la pieza | Qué significa |
|---|---|---|
| `open_loop` (IK offline → q directo) | **56.7 mm** → falla | no hay corrección |
| `closed_loop` (realimenta FK(encoders)) | **60.0 mm** → falla | corrige tracking/gravedad, **no** calibración |
| `closed_loop_vision` (error medido por «cámara», 0.5 mm de ruido) | **0.5 mm** → éxito | el lazo externo absorbe la calibración |
| `closed_loop` con calibración perfecta | **0.2 mm** → éxito | referencia |

Moverse en espacio **articular** solo se usa para el tramo grande inicial (desde `ready` hasta la aproximación); el resolved-rate local se atasca en límites/singularidades en movimientos grandes con cambio de orientación (se observó en pruebas).

### Sintonía
| Parámetro (`config.yaml → control.closed_loop`) | Valor | Efecto |
|---|---|---|
| `kp_pos` | 8 s⁻¹ | ancho de banda del lazo cartesiano (≈ 1.3 Hz). Sube con cuidado: el servo + latencia lo desestabilizan |
| `kp_ori` | 6 s⁻¹ | idem orientación |
| `max_cart_speed` | 0.25 m/s | tope de la punta |
| `max_joint_speed` | 1.5 rad/s | tope articular |
| `damping` | 0.03 | λ del DLS cerca de singularidades |
| `rate_hz` | 100 (sim) / ≤ 50 (real) | el bus serie Feetech limita; lee y escribe las 6 posiciones en un solo paquete sincronizado |

Orden de magnitud de la **resolución**: encoder 12 bits → 0.088° por tick ≈ 0.4 mm en la punta a 250 mm de radio. La holgura de engranajes (~0.5–1°) y la flexión de las piezas impresas dominan; por eso importa la visión.

---

## 4. Modelo MJCF: decisiones que conviene conocer

* **Masas** (`config/mass_config.yaml`): robot total ≈ 814 g (base 191, hombro 87, brazo sup. 119, antebrazo 114, muñeca 83, gripper 165 + piñón 10 + 2 dedos 23). Fusion tiene todo en «Steel» → se reasignó. **Pesa y ajusta**; luego `python tools/build_model.py`.
* **Fricción de contacto**: la fricción de MuJoCo por defecto «se arrastra» (*creep*) con pinzas que aprietan; el modelo usa `cone="elliptic" impratio="10" noslip_iterations="3"`. Sin eso la pieza se escapaba de entre los dedos (se depuró en simulación).
* **Colisión**: grupo 3 (cascos convexos por eslabón, `contype=2`); visual en grupo 2 (sin colisión). Robot↔robot no colisiona; robot↔entorno y robot↔piezas sí. Pads y piezas con fricción 1.5/0.8 y `condim=6`.
* **Piezas**: son cóncavas; cada una se descompone en 4 cascos convexos (base 26 mm, columna Ø16, brida Ø20, cabeza) — un único casco las convierte en cono y la pinza las expulsa.
* **Agarre**: centro del pad a **31.5 mm** de altura absoluta (borde inferior del pad ≥ 16.5 mm, por encima del disco base de 26 mm hasta z = 14.8 mm); los pads son de 13 mm de ancho × 30 mm de alto.
  Con la apertura de aproximación (`open_cmd_rad`=4.8 → ~70 mm) los dedos **no caben entre piezas vecinas** (casillas de 30 mm, dedos de ~17 mm de espesor): el demo aparta las demás piezas (`--keep_others` las deja).
  Con tablero lleno hay que **apertura mínima** (`gripper ≈ 3.0 rad` → ~45 mm) y/o girar el eje de cierre; es un tema de mecánica/estrategia pendiente.
* **Cámaras**: `overhead` (0, 210, 360 mm mirando hacia abajo, según `cam_h` de Fusion) y `wrist_cam` (aprox.).

---

## 5. Del simulador al robot real — lista de puesta en marcha

1. Instala: `pip install -r requirements.txt` y LeRobot con soporte Feetech (`pip install "lerobot[feetech]"`, o desde fuente según tu versión). Permisos del puerto: `sudo usermod -aG dialout $USER` (cierra sesión) y comprueba `ls /dev/ttyACM*`.
2. Calibra el follower con LeRobot como siempre (mismo `robot_id` que pongas en `config.yaml`).
3. **Gemelo pasivo**: `python control/mirror_real_to_sim.py` (torque OFF). Mueve cada junta a mano y compara con la ventana. Corrige `sign` y `offset_rad`.
   Con `calibrate_zero.py` puedes calcular los offsets poniendo el brazo en la pose `ready` (brazo vertical, antebrazo horizontal).
4. **Valida la FK en 3 puntos**: pon la punta sobre 3 casillas conocidas (p. ej. a1, e4, h8) y compara `kin.fk(q_leído)` con la posición medida con regla. Si el error > 3 mm, revisa offsets y el desfase lateral (7 mm).
5. **Masas**: pesa piezas y ajusta `mass_config.yaml`. Revisa también el *sag* (caída de la punta bajo gravedad) con el robot parado: debe parecerse al de `sim` (~0.5–1°).
6. `python control/run_real.py --src e2 --dst e4 --dry_run` (solo planifica) y después `--speed 0.3` **sin pieza**, con la mano sobre la alimentación.
7. Añade la **realimentación visual** (`vision_hook.py`) y compara `closed_loop` contra `closed_loop_vision` en el robot real como hiciste en simulación.

LeRobot por defecto usa un PID de posición suave en los servos (P bajo para evitar temblor): es normal que haya más *sag* y error estacionario que con kp=60 del simulador; el integrador del lazo cartesiano lo compensa. **[VERIFICAR]** los coeficientes de tu versión.

---

## 6. Parámetros de diseño del Fusion que ya usa el código (`fusion_export/joints_and_params.json`)

`sq` = 30 mm (casilla); `T_base_to_board` = (−120, 90, 0) mm (esquina a1); `board_t` = 10 mm; zonas de descarte: `disc_x0` = 140 mm, 3×5 casillas, `disc_y0` = 150 mm (simétricas ±X);
8 marcadores `marker_size` = 25 mm a `marker_margin` = 10 mm del tablero; poste de cámara en (180, 210) mm con lente a `cam_h` = 350 mm sobre el tablero;
tablón de 600×500 mm × 18 mm; tornillos de la base (`rob_front_*`, `rob_rear_*`). Los alcances `reach90_*`/`reach45_*` de tu Fusion coinciden con lo que da la IK de este modelo.

## 7. Limitaciones conocidas / trabajo pendiente

* Planificación sin comprobación de colisiones con piezas vecinas (solo en el demo se apartan). Siguiente paso natural: usar `data.contact` de MuJoCo para validar trayectorias, o RRT sobre este mismo modelo.
* Un solo pick & place; no hay lógica de captura (mover a zona de descarte: `Board.discard_slot` ya da las posiciones) ni de enroque/promociones.
* La IK es local (DLS): puede fallar cerca de singularidades o lejos de la semilla; `ik_multi` mitiga. Si necesitas garantías, añade IK analítica como semilla (ver §2).
* El modelo del servo es un PD ideal: no incluye zona muerta, backlash, límite de corriente real ni latencia del bus (~10–20 ms). Añádelos en `SimIO` para afinar la robustez antes de ir al hardware.
