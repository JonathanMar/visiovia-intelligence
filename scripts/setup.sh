#!/usr/bin/env bash
# Instalação do VisioVia Intelligence no Linux e no macOS.
#
#   ./scripts/setup.sh            # ambiente + dependências + .env + modelos obrigatórios e opcionais
#   ./scripts/setup.sh --dev      # também as ferramentas de desenvolvimento (pytest, ruff, pre-commit)
#   ./scripts/setup.sh --no-models
#   ./scripts/setup.sh --no-config   # não abre a configuração inicial (administrador e opções) no fim
#
# Depois: ./start.sh   e abra http://127.0.0.1:8000
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_DIR="$REPO_ROOT/vision-platform/services/inference-service"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
DEV=false
MODELS=true
CONFIG=true

for arg in "$@"; do
  case "$arg" in
    --dev) DEV=true ;;
    --no-models) MODELS=false ;;
    --no-config) CONFIG=false ;;
    -h|--help) sed -n 2,10p "$0"; exit 0 ;;
    *) echo "Opção desconhecida: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
warn() { printf 'AVISO: %s\n' "$*" >&2; }

step "Python"
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
  done
fi
# numpy 1.26 e onnxruntime 1.18 (requirements.txt) só têm pacotes prontos até o Python 3.12.
INSTALE_PY="Instale o 3.12 (Ubuntu: sudo apt install python3.12 python3.12-venv; macOS: brew install python@3.12) ou indique outro: PYTHON=python3.12 ./scripts/setup.sh"
[[ -n "$PY" ]] || { echo "Python 3.10 a 3.12 não encontrado. $INSTALE_PY" >&2; exit 1; }
"$PY" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' \
  || { echo "É preciso Python 3.10 a 3.12 (encontrado: $("$PY" -V 2>&1)). $INSTALE_PY" >&2; exit 1; }
echo "$("$PY" -V) em $PY"

step "Ambiente virtual ($VENV_DIR)"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PY" -m venv "$VENV_DIR" || { echo "Falhou. No Debian/Ubuntu: sudo apt install python3-venv" >&2; exit 1; }
fi
VPY="$VENV_DIR/bin/python"
"$VPY" -m pip install --upgrade pip --quiet

step "Dependências"
"$VPY" -m pip install -r "$SERVICE_DIR/requirements.txt"
if $DEV; then
  "$VPY" -m pip install -r "$SERVICE_DIR/requirements-dev.txt"
  if [[ -d "$REPO_ROOT/.git" ]]; then "$VENV_DIR/bin/pre-commit" install || warn "pre-commit não instalou os hooks"; fi
fi

step "Configuração (.env)"
if [[ -f "$SERVICE_DIR/.env" ]]; then
  echo "Mantido: $SERVICE_DIR/.env já existe."
else
  cp "$SERVICE_DIR/.env.example" "$SERVICE_DIR/.env"
  chmod 600 "$SERVICE_DIR/.env"
  echo "Criado: $SERVICE_DIR/.env (a partir do .env.example)"
fi

if $MODELS; then
  step "Modelos ONNX (models_local/)"
  "$VPY" "$REPO_ROOT/scripts/download_models.py" || warn "faltou algum modelo obrigatório (veja acima)"
fi

step "FFmpeg (só para câmera RTSP em segundo plano)"
if command -v ffmpeg >/dev/null 2>&1; then
  echo "ok: $(ffmpeg -version | head -n1)"
else
  warn "ffmpeg não encontrado. Painel, fotos e vídeos funcionam sem ele; para RTSP: sudo apt install ffmpeg (ou brew install ffmpeg)."
fi

# Configuração inicial (administrador e opções) só num terminal de verdade; na CI e em pipes, pula.
if $CONFIG && [[ -t 0 && -t 1 && -z "${CI:-}" ]]; then
  step "Configuração inicial"
  "$VENV_DIR/bin/python" "$REPO_ROOT/scripts/configurar.py" primeira-vez || warn "Configuração inicial não terminou; rode ./scripts/configurar.sh depois."
fi

step "Pronto"
cat <<EOF
Para iniciar:   ./start.sh
Depois abra:    http://127.0.0.1:8000   (sem administrador? ./scripts/configurar.sh primeira-vez)
Configurar:     ./scripts/configurar.sh   (usuários, opções do .env, modelos, situação)
Testes:         ./scripts/setup.sh --dev && $VENV_DIR/bin/python -m pytest
EOF
