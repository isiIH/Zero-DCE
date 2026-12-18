#!/usr/bin/env bash
set -e

IMAGE_NAME="go2_zero_dce_foxy"
TAG="latest"

echo "[INFO] Construyendo imagen Docker: ${IMAGE_NAME}:${TAG}..."
docker build -t "${IMAGE_NAME}:${TAG}" .
echo "[OK] Imagen construida exitosamente."