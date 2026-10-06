#!/bin/bash
# Script de inicialização do VisioVia Dashboard (Ambiente Local/TCC)

# Para a execução se houver erros críticos
set -e

# Descobre a pasta raiz do projeto automaticamente
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="${PROJECT_ROOT}/vision-platform/services/inference-service"

echo "=========================================================="
echo "🚀 Iniciando VisioVia Intelligence - Dashboard"
echo "=========================================================="

# Configurações de diretórios locais (evita o Erro de Permissão no /data)
export RTSP_URL=${RTSP_URL:-"rtsp://dummy"}
export SQLITE_PATH="${SERVICE_DIR}/data/visiovia.db"
export FRAMES_DIR="${SERVICE_DIR}/data/frames"

# Aponta o modelo COCO real (gerado pelo ultralytics) diretamente do repo
COCO_MODEL="${PROJECT_ROOT}/models/yolov8n.onnx"
if [ -f "$COCO_MODEL" ]; then
    export COCO_MODEL_PATH="$COCO_MODEL"
    echo "🧠 COCO Model    : $COCO_MODEL"
else
    echo "⚠️  COCO Model    : não encontrado (modo mock)"
fi

# Threshold padrão YOLOv8 (0.25) para máxima sensibilidade e captura de veículos distantes
export COCO_CONFIDENCE_THRESHOLD=0.25

# Garante que a pasta de frames local exista antes de começar
mkdir -p "${FRAMES_DIR}"

echo "📂 Banco de Dados : ${SQLITE_PATH}"
echo "🖼️  Pasta de Frames: ${FRAMES_DIR}"
echo "🌐 Acesso Local   : http://localhost:8000"
echo "=========================================================="

# Entra na pasta do serviço
cd "${SERVICE_DIR}"

# Caminho do Uvicorn dentro do seu ambiente virtual
VENV_UVICORN="${PROJECT_ROOT}/.venv/bin/uvicorn"

if [ ! -f "$VENV_UVICORN" ]; then
    echo "❌ Erro: Uvicorn não encontrado em $VENV_UVICORN."
    echo "Certifique-se de que as dependências estão instaladas."
    exit 1
fi

# Inicia a aplicação usando uvicorn com auto-reload
exec "$VENV_UVICORN" main:app --host 0.0.0.0 --port 8000 --reload
