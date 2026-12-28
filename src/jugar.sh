#!/bin/bash
# UN SOLO COMANDO: abre el visor en vivo y arranca la partida (juego en esta terminal; al salir se cierra el visor).
#   ./jugar.sh                      partida nueva, automatica y con revision
#   ./jugar.sh --continuar          sigue la ultima partida
# Cada movimiento del robot va PARK -> PLAY -> jugada -> PLAY -> PARK (control/ruta.py). Para el camino anterior: ./jugar.sh --sin_play
# Opciones de velocidad: --turno_rapido --centrado_rapido
#   Con ambas, los avances simples de peon negro usan el perfil rapido (control/ciclo_magnetico.py). Su velocidad se escala con SO101_VEL_ESCALA (0.2-1.0, por defecto 0.5):
#     SO101_VEL_ESCALA=0.5 ./jugar.sh --turno_rapido --centrado_rapido   # primera prueba (~9 s de movimiento planificado)
#     SO101_VEL_ESCALA=0.7 ./jugar.sh --turno_rapido --centrado_rapido   # ~6.7 s
#   El camino antiguo (campana.py), que usan casi todas las jugadas, se acelera con SO101_VEL_LEGADO (con ambas opciones; por defecto 0):
#     SO101_VEL_LEGADO=0 ./jugar.sh ...   # como antes de la aceleracion
#     SO101_VEL_LEGADO=1 ./jugar.sh ...   # experimental moderado: modo agil, esperas de convergencia de 1.0 s, aproximacion/giro mas rapidos, rutas altas a 1.8 rad/s con rampas, transporte hasta factor 0.5
#     SO101_VEL_LEGADO=2 ./jugar.sh ...   # rapido: ademas servos a 2400 pasos/s, esperas de 0.6 s, transporte hasta 0.9 y ruta PARK<->PLAY a 1.8 rad/s
#     SO101_VEL_ESCALA=1.0 ./jugar.sh --turno_rapido --centrado_rapido   # ~4.9 s: 3.2 rad/s de pico; sube solo tras probar 0.5 y 0.7 y ver 'seguimiento_max_cuentas' en MEDICIONES
# Tras las jugadas del robot NO se pide nada por teclado (para volver a anotar comentarios: --comentarios)
cd "$(dirname "$0")"
for opcion in "$@"; do [[ $opcion == --vision_red ]] && export SO101_VISION_RED=1; done   # el visor lee igual que el juego
visor_args=(--real --abrir)
imantado=false
referencia=""
estado=""
opciones=("$@")
for ((indice=0; indice<${#opciones[@]}; indice++)); do
    case "${opciones[indice]}" in
        --centrar_casilla) imantado=true ;;
        --vision_hibrida)
            siguiente=${opciones[indice+1]:-}
            if [[ -n "$siguiente" && "$siguiente" != -* ]]; then
                referencia=$siguiente
            else
                referencia=reports/vision_hibrida/montaje_a
            fi
            ;;
        --vision_hibrida=*) referencia=${opciones[indice]#*=} ;;
        --estado) estado=${opciones[indice+1]:-} ;;
        --estado=*) estado=${opciones[indice]#*=} ;;
    esac
done
if $imantado && [[ -n "$referencia" ]]; then
    visor_args+=(--referencia-tablero "$referencia")
fi
if [[ -n "$estado" ]]; then
    visor_args+=(--estado "$estado")
fi
pkill -f "control/visor/servidor.py" 2>/dev/null && sleep 1
mkdir -p reports
./py.sh control/visor/servidor.py "${visor_args[@]}" > reports/visor.log 2>&1 &
VISOR=$!
trap 'kill $VISOR 2>/dev/null' EXIT
sleep 1
if ! kill -0 $VISOR 2>/dev/null; then echo "AVISO: el visor no arranco (ver reports/visor.log); la partida sigue sin el."; else echo "Visor: http://127.0.0.1:8770  (F11 = pantalla completa)"; fi
turno_rapido=false
centrado_rapido=false
for opcion in "$@"; do
    case "$opcion" in
        --turno_rapido) turno_rapido=true ;;
        --centrado_rapido) centrado_rapido=true ;;
    esac
done
opciones_juego=("$@")
if ! $turno_rapido || ! $centrado_rapido; then
    opciones_juego=(--revisar "${opciones_juego[@]}")
fi
while true; do
    ./py.sh control/jugar.py --auto "${opciones_juego[@]}"
    codigo=$?
    if [[ $codigo -ne 21 ]]; then
        exit "$codigo"
    fi
    nueva=()
    for opcion in "${opciones_juego[@]}"; do
        if [[ $opcion != --continuar ]]; then
            nueva+=("$opcion")
        fi
    done
    opciones_juego=("${nueva[@]}")
done
