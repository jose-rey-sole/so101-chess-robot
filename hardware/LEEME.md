# Hardware y modelos

## Montaje (lo que consta en el código y la documentación del proyecto)

| Elemento | Detalle |
|---|---|
| Brazo | SO-101 *follower* de 5 articulaciones + pinza, servos Feetech STS3215 (bus serie por un adaptador USB) |
| Pinza | Robonine, cremallera-piñón, con dedos y almohadillas de TPU (`hardware/fusion_export`) |
| Cámara fija | USB Redragon 1080p, cenital, calibrada con retícula del tablero (`src/camera_calib/cameras.py`) |
| Cámara de muñeca | USB Arducam 5 MP en la pinza (*eye-in-hand*) |
| Tablero | De papel/imantado sobre un tablón; las casillas rectangulares y su origen están en `configs/config.yaml → board` |
| Piezas | Impresas en 3D; sus medidas están en `hardware/model/robot_workspace/robot_workspace.xml` |
| Cómputo | Portátil con Ubuntu 22.04 y GPU NVIDIA (CUDA 12.8) para las redes de percepción |

## Carpetas

- `model/` — modelo MuJoCo: `so101_robonine.xml` (solo robot), `scene_chess.xml` (escena antigua) y `robot_workspace/robot_workspace.xml` (**escena vigente**, la que muestra el visor), con las mallas STL. `robot_workspace/LEEME.md` explica el modelo.
- `fusion_export/` — exportación cruda del documento Fusion `Robot_workspace_prueba_gripper`: mallas por cuerpo, `joints_and_params.json`, manifiesto. Sin los `.step`/`.f3d` completos (pesaban 43 MB). `src/tools/build_model.py` regenera el MJCF desde aquí.

Las masas e inercias del modelo son **asumidas** (ver `configs/mass_config.yaml`); pesa tu robot y ajústalas si vas a usar la simulación dinámica. El origen y la licencia de las mallas están en `THIRD_PARTY_NOTICES.md` (varias sin verificar).
