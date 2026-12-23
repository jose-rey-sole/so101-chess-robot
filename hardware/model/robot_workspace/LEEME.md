# Modelo MuJoCo del SO101 con pinza Robonine

Exportado del diseño **Robot_workspace_prueba_gripper** de Autodesk Fusion. La escena reproduce su pose inicial y contiene el brazo de base fija, la pinza, el tablón, el tablero y las 32 piezas móviles. Las mallas STL usan metros y se cargan mediante rutas relativas.

## Abrir la simulación

Extrae el ZIP y ejecuta estos comandos desde la carpeta que contiene el XML. Si ya tienes instalado MuJoCo, pasa directamente al segundo comando.

~~~powershell
python -m pip install "mujoco==4.1.0"
python -m mujoco.viewer --mjcf robot_workspace.xml
~~~

En el visor, activa el panel **Control** para mover las articulaciones. Los controles son consignas de posición en radianes. La consigna cero corresponde a la pose del CAD. Para la pinza, **0 rad** abre y **5.55538 rad** cierra. Cada dedo recorre hasta **40 mm**.

| Control | Articulación de Fusion | Rango en radianes |
| --- | --- | --- |
| shoulder_pan | J_shoulder_pan | −1.91986 a 1.91986 |
| shoulder_lift | J_shoulder_lift | −0.19413 a 3.29653 |
| elbow_flex | J_elbow_flex | −3.26667 a 0.11333 |
| wrist_flex | J_wrist_flex | −1.63397 a 1.68215 |
| wrist_roll | J_wrist_roll_Robonine | −2.74715 a 2.83791 |
| gripper | J_engranaje | 0 a 5.55538 |

El sitio **tcp_pinza** señala el punto medio entre las almohadillas en la pose inicial. Las dos relaciones de movimiento del CAD coordinan los dedos con el engranaje.

## Supuestos físicos

- Las masas e inercias proceden de los materiales asignados en Fusion. Los actuadores usan ganancias y límites de esfuerzo de simulación, con compensación de gravedad para el robot.
- Las carcasas exteriores, los dedos, las almohadillas y las piezas usan envolventes convexas para contactos. El tablón y el tablero usan cajas. Las autocolisiones del robot y el magnetismo del tablero están desactivados.
- El modelo conserva los colores base de Fusion. Las superficies se muestran con materiales simples del visor.

La exportación se verificó en MuJoCo 4.1.0. Se comprobó el movimiento de los seis actuadores, el recorrido coordinado de los dedos y el apoyo de las 32 piezas en el tablero.

