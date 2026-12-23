# fusion_export — lo crudo exportado de Fusion 360

Documento: `Robot_workspace_prueba_gripper` (RSLabs / Pruebas). Unidades: **mm** (mallas, orígenes de junta), radianes. Marco = mundo de Fusion.

| Archivo | Contenido |
|---|---|
| `cad/Robot_workspace_prueba_gripper.step` | Todo el ensamble (STEP, 24 MB) — para abrir en cualquier CAD. |
| `cad/Robot_workspace_prueba_gripper.f3d`  | Archivo de Fusion (20 MB) — re-importable en Fusion. |
| `bodies/<ENLACE>/<occ>_<cuerpo>.stl` | Una malla por cuerpo visible, **en coordenadas mundo, pose cero de Fusion**. Enlaces: `L0` base, `L1` hombro (Rotation_Pitch), `L2` brazo sup., `L3` antebrazo, `L4` muñeca, `L5` gripper (estático), `G` piñón, `F1`/`F2` dedos, `E02..E09` entorno. |
| `bodies_manifest.json` | Para cada malla: enlace, tipo (`print`/`servo`/`hw`/`metal`/`camera`/`env`), componente, volumen, grupo de servo, color, bbox y COM (mm). |
| `joints_and_params.json` | 8 juntas as-built (origen, eje, límites; `occ_one/occ_two`) + los ~100 parámetros de usuario de Fusion (tablero, descartes, cámara, alcances...). |
| `pieces/*.stl`, `piece_instances.json` | 6 tipos de pieza en su marco de componente y la transformación (cm) de las 32 instancias visibles. |

Asignación de cuerpos a eslabones (tornillería, servos, electrónica): servos → eslabón *padre* de la junta que mueven (emparejados por distancia al origen de junta);
piezas sueltas → eslabón estructural más cercano. Las piezas ocultas de Fusion (plantillas `Pieza_*:1`, marcos de referencia, mapa de alcance) no se exportan como geometría.
