# Calibración de referencia

Estos archivos son la calibración **del montaje original** (un robot, dos cámaras, un tablero concreto). Con otra cámara, otro tablero o el robot desmontado hay que **recalibrar**; no los uses como verdad para otro montaje.

| Ruta | Qué es |
|---|---|
| `intrinsics_global.yaml`, `intrinsics_wrist.yaml` | Intrínsecos (K, distorsión, error de reproyección) de la cámara fija y la de muñeca. Se leen directamente desde aquí. |
| `patterns/` | Patrones imprimibles: ChArUco 6×8, marcadores ArUco (casilla, seguimiento, pinza). Se regeneran con `src/tools/generar_*.py`. |
| `phase5_handeye/`, `phase5_camera_pnp/` | Mano-ojo, retícula de la cámara fija (`lattice_fija_px.npy`), homografía del tablero, compensación de destino. |
| `centrado/` | Modelo de centrado lateral/radial por pieza (IBVS de muñeca) y alturas calibradas. |
| `rutas/` | Rutas articulares PARK ↔ PLAY. |
| `precision/tuning/`, `tvlqr/` | Ganancias recomendadas de los servos y modelo del servo. |
| `calibracion_magnetico/`, `vision_hibrida/`, `tablero_chillon/` | Referencias del tablero imantado y fiduciales. |

**Cómo usarlas.** El código lee y escribe estos archivos en `src/reports/` (la carpeta de ejecución, ignorada por git). Para dejarlos en su sitio:

```bash
bash scripts/instalar_calibracion.sh      # copia calibration/<carpeta> -> src/reports/<carpeta> sin sobrescribir
```

Los datos de calibración de los módulos `calibrado/`, `dinamica/` y `vision_red/` (cinemática calibrada, modelo del tablero, modelo dinámico, ganancias, pesos de las redes) viven **junto a su código** en `src/calibrado/`, `src/dinamica/` y `src/vision_red/`, porque esos módulos los leen desde su propia carpeta.
