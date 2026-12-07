#!/usr/bin/env bash
# Sobe só a API + dashboard (sem workers de captura/inferência e sem fonte sintética).
# Uso: scripts/run-dashboard-dev.sh [porta]   (padrão 8000; encerre com Ctrl+C)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_DIR="$REPO_ROOT/vision-platform/services/inference-service"
VENV_PY="${VENV_PY:-$HOME/.venvs/visiovia-dev/bin/python}"
DEV_ROOT="${DEV_ROOT:-$HOME/.local/share/visiovia-dev}"
PORT="${1:-8000}"

[ -x "$VENV_PY" ] || { echo "venv não encontrado: $VENV_PY" >&2; exit 1; }
mkdir -p "$DEV_ROOT/validacao-frames"

export ENABLE_BACKGROUND_PIPELINE=false
export ALLOW_SYNTHETIC_DEMO=false
export RTSP_URL="disabled://no-camera"
export CAMERA_ID="development"
export SQLITE_PATH="${SQLITE_PATH:-$DEV_ROOT/validacao.db}"   # banco limpo, só com registros que têm snapshot
export FRAMES_DIR="${FRAMES_DIR:-$DEV_ROOT/validacao-frames}"
export SAVE_FRAMES=true   # necessário para snapshot e "Validação rápida" (fila só lista registros com imagem)
export LOG_LEVEL="${LOG_LEVEL:-INFO}"
export PYTHONPATH="$SERVICE_DIR"

cd "$SERVICE_DIR"
echo "Dashboard: http://127.0.0.1:$PORT  (API docs: /docs)"
exec "$VENV_PY" -m uvicorn main:app --host 127.0.0.1 --port "$PORT"
