#!/usr/bin/env bash
set -e

IMAGE_NAME="go2_zero_dce_foxy:latest"
CONTAINER_NAME="foxy_go2"
WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Permitir ventanas gráficas locales (por si usas Rerun con spawn=True)
xhost +local:docker >/dev/null 2>&1 || true

# Si el contenedor ya está corriendo, entra directamente
if [ "$(docker ps -q -f name=^/${CONTAINER_NAME}$)" ]; then
    echo "[INFO] Entrando al contenedor en ejecución '${CONTAINER_NAME}'..."
    docker exec -it "${CONTAINER_NAME}" bash
    exit 0
fi

# Si existe detenido, lo inicia y entra
if [ "$(docker ps -aq -f name=^/${CONTAINER_NAME}$)" ]; then
    echo "[INFO] Iniciando contenedor existente '${CONTAINER_NAME}'..."
    docker start -ai "${CONTAINER_NAME}"
    exit 0
fi

# Si no existe, lo crea de forma persistente
echo "[INFO] Creando contenedor '${CONTAINER_NAME}'..."
GPU_FLAG=""
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_FLAG="--gpus all"
fi

VIDEO_FLAG=""
if [ -e /dev/video0 ]; then
    VIDEO_FLAG="--device=/dev/video0"
fi

docker run -it \
    --name "${CONTAINER_NAME}" \
    --net=host \
    ${GPU_FLAG} \
    ${VIDEO_FLAG} \
    -e DISPLAY="${DISPLAY}" \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "${WS_DIR}:/ws" \
    -w /ws \
    "${IMAGE_NAME}" \
    bash