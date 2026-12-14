#!/usr/bin/env bash
# Script de inicialização do VisioVia Intelligence (inference-service).
# Uso:
#   ./start.sh                         # Modo dashboard (API + Live vídeos/uploads, porta 8000)
#   ./start.sh --mode full --demo      # Pipeline completo em background + demo sintético
#   ./start.sh --port 8080 --reload    # Porta customizada com recarregamento automático
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="$REPO_ROOT/vision-platform/services/inference-service"
DATA_ROOT="${VISIOVIA_DATA_DIR:-$HOME/.local/share/visiovia-dev}"

MODE="dashboard"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
RTSP_URL_ARG=""
ENABLE_DEMO="false"
RELOAD_FLAG=""

usage() {
  cat <<EOF
Uso: ./start.sh [opções]

Opções:
  --mode <dashboard|full>   Modo de execução (padrão: dashboard)
                              dashboard: inicia API, dashboard, upload e /api/live (sem workers RTSP)
                              full:      inicia também os 5 workers em background (RTSP + cascata ONNX)
  --host <ip>               Endereço de escuta (padrão: 127.0.0.1)
  --port <porta>            Porta HTTP (padrão: 8000)
  --rtsp <url>              URL RTSP (padrão: disabled://no-camera no modo dashboard; rtsp://dummy no modo full)
  --demo                    Habilita câmera sintética de demonstração (ALLOW_SYNTHETIC_DEMO=true)
  --reload                  Habilita auto-reload do Uvicorn (desenvolvimento)
  -h, --help                Exibe esta ajuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --host)
      HOST="${2:-}"
      shift 2
      ;;
    --port)
      PORT="${2:-}"
      shift 2
      ;;
    --rtsp)
      RTSP_URL_ARG="${2:-}"
      shift 2
      ;;
    --demo)
      ENABLE_DEMO="true"
      shift
      ;;
    --reload)
      RELOAD_FLAG="--reload"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Opção desconhecida: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$MODE" != "dashboard" && "$MODE" != "full" ]]; then
  echo "Erro: --mode deve ser 'dashboard' ou 'full' (recebido: '$MODE')." >&2
  exit 2
fi

resolve_python() {
  local candidates=()
  [[ -n "${VENV_PY:-}" ]] && candidates+=("$VENV_PY")
  candidates+=(
    "$REPO_ROOT/.venv/bin/python"
    "$HOME/.venvs/visiovia-dev/bin/python"
    "$(command -v python3 || true)"
  )
  for py in "${candidates[@]}"; do
    if [[ -n "$py" && -x "$py" ]] && "$py" -c "import uvicorn, fastapi" 2>/dev/null; then
      echo "$py"
      return 0
    fi
  done
  return 1
}

PYTHON_BIN="$(resolve_python || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "Erro: nenhum ambiente Python com uvicorn/fastapi encontrado." >&2
  echo "Rode antes ./scripts/setup.sh (cria o .venv) ou defina VENV_PY=/caminho/para/python." >&2
  exit 1
fi

if [[ "$MODE" == "full" ]]; then
  export ENABLE_BACKGROUND_PIPELINE="true"
  export RTSP_URL="${RTSP_URL_ARG:-${RTSP_URL:-rtsp://dummy}}"
  export SAVE_FRAMES="${SAVE_FRAMES:-true}"
else
  export ENABLE_BACKGROUND_PIPELINE="false"
  export RTSP_URL="${RTSP_URL_ARG:-${RTSP_URL:-disabled://no-camera}}"
  export SAVE_FRAMES="${SAVE_FRAMES:-true}"   # snapshots para a "Validação rápida" (TCC)
fi

export ALLOW_SYNTHETIC_DEMO="${ALLOW_SYNTHETIC_DEMO:-$ENABLE_DEMO}"
export CAMERA_ID="${CAMERA_ID:-camera-01}"
export SQLITE_PATH="${SQLITE_PATH:-$DATA_ROOT/visiovia.db}"
export FRAMES_DIR="${FRAMES_DIR:-$DATA_ROOT/frames}"
export LOG_LEVEL="${LOG_LEVEL:-INFO}"
export PYTHONPATH="$SERVICE_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "${SSL_CERT_FILE:-}" ]]; then
  if [[ -r /etc/ssl/certs/ca-certificates.crt ]]; then
    export SSL_CERT_FILE="/etc/ssl/certs/ca-certificates.crt"
  else
    CERT_PATH="$("$PYTHON_BIN" -c "import certifi; print(certifi.where())" 2>/dev/null || true)"
    if [[ -n "$CERT_PATH" && -r "$CERT_PATH" ]]; then
      export SSL_CERT_FILE="$CERT_PATH"
    fi
  fi
fi

mkdir -p "$(dirname "$SQLITE_PATH")" "$FRAMES_DIR"

echo "============================================================"
echo "VisioVia Intelligence — Inicialização ($MODE)"
echo "Python      : $PYTHON_BIN"
echo "URL         : http://$HOST:$PORT  (API docs: /docs)"
echo "Pipeline BG : $ENABLE_BACKGROUND_PIPELINE"
echo "Demo Sint.  : $ALLOW_SYNTHETIC_DEMO"
echo "SQLite      : $SQLITE_PATH"
echo "Frames      : $FRAMES_DIR"
echo "============================================================"

cd "$SERVICE_DIR"
if [[ -n "$RELOAD_FLAG" ]]; then
  exec "$PYTHON_BIN" -m uvicorn main:app --host "$HOST" --port "$PORT" --reload
else
  exec "$PYTHON_BIN" -m uvicorn main:app --host "$HOST" --port "$PORT"
fi
