# Partida real automatica: guia

## Arrancar (desde `SO101_Robonine_MuJoCo/`)
    ./py.sh control/jugar.py --auto          # SIN teclado: la camara detecta las jugadas y el robot mueve solo
    ./py.sh control/jugar.py                 # 32 piezas
    ./py.sh control/jugar.py --peones        # solo peones (modo ya probado)
    ./py.sh control/jugar.py --continuar     # seguir la ultima partida
    ./py.sh control/jugar.py --sin_robot     # ensayo sin mover el brazo

## Antes de empezar
- Brazo aparcado o en reposo, USB y alimentacion conectados, camaras USB conectadas.
- Misma luz durante toda la partida; no tocar la camara fija ni el tablero.
- Mesa libre a la derecha de la imagen de la camara (zona de descarte, izquierda del robot).
- Una persona junto a la alimentacion.

## Estado de validacion
- Probado en el robot: movimientos y una captura de PEONES.
- NO validado: agarre de torre, caballo, alfil, dama y rey; enroque; al paso; promocion; piezas altas vecinas.

## Que observar (anotar el codigo en "OBSERVACION")
| Codigo | Que mirar | Detalle que ayuda |
|---|---|---|
| A1 | Los dedos chocan o rozan la pieza al bajar | casilla, hacia que lado |
| A2 | Cierra y no agarra, o se le escapa | tipo de pieza; ¿se escapa al subir o al viajar? |
| A3 | Agarra demasiado alto, bajo o torcido | altura aproximada |
| V1 | Tumba o arrastra una vecina al bajar o despegar | cual y hacia donde (hacia el robot / lateral) |
| V2 | La pieza que lleva golpea otra al viajar | cual |
| S1 | La suelta descentrada | mm aproximados y direccion |
| S2 | La suelta desde alto, se tambalea o cae | |
| S3 | Al retirarse engancha la pieza soltada | |
| M1 | Tiembla o va a tirones | en que etapa y que parte del brazo |
| C1 | Lee mal tu jugada o la verificacion falla sin motivo | casillas que indica |
| R1 | Movimiento fuera de alcance | casillas |
| T1 | Temperatura, ruido raro, cable que engancha, desconexion | |

Ejemplo de observacion: `A2 alfil f8, se escapa al subir`.

## Si el robot para
Sigue el dialogo: sujeta la pieza, aparta las vecinas que pueda arrastrar, abre el gripper y aparca.
Ante un golpe fuerte, corta la alimentacion.

## Que enviar despues
La carpeta `reports/partidas/<fecha>/` (registro.txt, observaciones.csv y fotos) y, si puedes, un video.

## Modo --auto
- Mueve tu pieza y retira la mano: la jugada se detecta con el tablero quieto unos segundos.
- Antes de mover, el robot pita y cuenta 6 s sin manos sobre el tablero. Mueve aunque haya avisos de riesgo: mano en la alimentacion.
- Pide teclado solo si el robot para con error. Ctrl+C para salir.
- La camara no distingue una pieza inclinada o mal centrada dentro de su casilla.

## Arco continuo

Simulación con la pose PLAY grabada y un rey vecino en b5.

```bash
./py.sh control/campana.py d4 d5 --pieza pawn --rapido --negras --vecinos --color_pieza N --mejorado --via_play --arco_continuo --ocupacion '{"b5":"king"}' --solo_simular
```

`./jugar.sh --arco_continuo` activa el flujo en el robot para las piezas con centrado de muñeca calibrado. La partida aporta los tipos y casillas de las piezas vecinas. El arco se vuelve a comprobar después de la corrección de muñeca y antes de bajar. La vuelta a PARK aprovecha la cámara fija para verificar la jugada si el tablero se ve con claridad.

Las pruebas del arco usan la geometría y el tablero actuales. La suelta de 0–1 mm es una estimación geométrica que requiere verificar la altura real del tablero y recalibrar el agarre al instalar el conjunto imantado. Las piezas blancas y el descarte mantienen su recorrido habitual.
