#!/bin/bash
# Script de inicialização do VisioVia Intelligence - Dashboard
# Inclui verificações, instalações, configuração de ambiente e download de modelos

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="${PROJECT_ROOT}/vision-platform/services/inference-service"
VENV_DIR="${PROJECT_ROOT}/.venv"
MODELS_DIR="${PROJECT_ROOT}/models"
MODELS_LOCAL_DIR="${PROJECT_ROOT}/models_local"

echo "=========================================================="
echo "🚀 Iniciando VisioVia Intelligence - Dashboard"
echo "=========================================================="

# 1. Verifica se está no diretório correto
if [ ! -f "${PROJECT_ROOT}/README.md" ]; then
    echo "❌ Execute este script a partir da raiz do projeto"
    exit 1
fi

# 2. Verifica/cria ambiente virtual
if [ ! -d "${VENV_DIR}" ]; then
    echo "📦 Criando ambiente virtual Python..."
    python3 -m venv "${VENV_DIR}"
fi

# 3. Ativa ambiente virtual e atualiza pip
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip -q

# 4. Instala dependências
echo "📦 Verificando/instalando dependências..."
if [ -f "${SERVICE_DIR}/requirements.txt" ]; then
    pip install -r "${SERVICE_DIR}/requirements.txt" -q
else
    echo "⚠️  requirements.txt não encontrado, instalando dependências básicas..."
    pip install ultralytics onnxruntime opencv-python numpy pydantic pydantic-settings fastapi uvicorn sqlalchemy python-multipart -q
fi

# 5. Verifica/instala onnx (para exportação de modelos)
pip install onnx onnxslim -q 2>/dev/null || true

# 6. Cria diretórios necessários
mkdir -p "${SERVICE_DIR}/data"
mkdir -p "${SERVICE_DIR}/data/frames"
mkdir -p "${MODELS_DIR}"
mkdir -p "${MODELS_LOCAL_DIR}"

# 7. Configura variáveis de ambiente
export RTSP_URL=${RTSP_URL:-"rtsp://dummy"}
export SQLITE_PATH="${SERVICE_DIR}/data/visiovia.db"
export FRAMES_DIR="${SERVICE_DIR}/data/frames"
export COCO_CONFIDENCE_THRESHOLD=0.25

# 8. Baixa/verifica modelos
echo "🔍 Verificando modelos..."

# COCO (YOLOv8n) - modelo base para detecção de veículos/motos
COCO_MODEL="${MODELS_DIR}/yolov8n.onnx"
COCO_MODEL_PT="${MODELS_DIR}/yolov8n.pt"
if [ ! -f "${COCO_MODEL}" ]; then
    echo "⬇️  Baixando YOLOv8n (COCO)..."
    python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='onnx', imgsz=640)
import shutil
shutil.move('yolov8n.onnx', '${COCO_MODEL}')
shutil.move('yolov8n.pt', '${COCO_MODEL_PT}')
print('✅ YOLOv8n baixado e exportado')
"
else
    echo "✅ COCO Model: ${COCO_MODEL}"
fi
export COCO_MODEL_PATH="${COCO_MODEL}"

# Helmet model (YOLOv11s customizado)
HELMET_MODEL_PT="${MODELS_DIR}/helmet.pt"
HELMET_MODEL_ONNX="${MODELS_DIR}/helmet.onnx"
if [ ! -f "${HELMET_MODEL_PT}" ]; then
    echo "⚠️  helmet.pt não encontrado em ${MODELS_DIR}/"
    echo "   Coloque o modelo treinado de capacete em models/helmet.pt"
else
    if [ ! -f "${HELMET_MODEL_ONNX}" ]; then
        echo "🔄 Exportando helmet.pt para ONNX..."
        python3 -c "
from ultralytics import YOLO
model = YOLO('${HELMET_MODEL_PT}')
model.export(format='onnx', imgsz=416)
import shutil
shutil.move('helmet.onnx', '${HELMET_MODEL_ONNX}')
print('✅ Helmet model exportado para ONNX')
"
    else
        echo "✅ Helmet Model: ${HELMET_MODEL_ONNX}"
    fi
fi

# Seatbelt model
SEATBELT_MODEL_PT="${MODELS_DIR}/seatbelt.pt"
SEATBELT_MODEL_ONNX="${MODELS_DIR}/seatbelt.onnx"
if [ ! -f "${SEATBELT_MODEL_PT}" ]; then
    echo "⚠️  seatbelt.pt não encontrado em ${MODELS_DIR}/"
else
    if [ ! -f "${SEATBELT_MODEL_ONNX}" ]; then
        echo "🔄 Exportando seatbelt.pt para ONNX..."
        python3 -c "
from ultralytics import YOLO
model = YOLO('${SEATBELT_MODEL_PT}')
model.export(format='onnx', imgsz=640)
import shutil
shutil.move('seatbelt.onnx', '${SEATBELT_MODEL_ONNX}')
print('✅ Seatbelt model exportado para ONNX')
"
    else
        echo "✅ Seatbelt Model: ${SEATBELT_MODEL_ONNX}"
    fi
fi

# 9. Cria symlinks em models_local para execução fora do Docker
echo "🔗 Criando links locais..."
ln -sf "${MODELS_DIR}/helmet.onnx" "${MODELS_LOCAL_DIR}/helmet.onnx" 2>/dev/null || true
ln -sf "${MODELS_DIR}/seatbelt.onnx" "${MODELS_LOCAL_DIR}/seatbelt.onnx" 2>/dev/null || true
ln -sf "${MODELS_DIR}/yolov8n.onnx" "${MODELS_LOCAL_DIR}/yolov8n.onnx" 2>/dev/null || true

# 10. Exporta paths dos modelos para o serviço
export MODEL_PATH="${MODELS_LOCAL_DIR}/helmet.onnx"
export SEATBELT_MODEL_PATH="${MODELS_LOCAL_DIR}/seatbelt.onnx"
export COCO_MODEL_PATH="${MODELS_LOCAL_DIR}/yolov8n.onnx"

# 11. Verifica se modelos existem
echo ""
echo "📋 Resumo dos modelos:"
for model in "${MODEL_PATH}" "${SEATBELT_MODEL_PATH}" "${COCO_MODEL_PATH}"; do
    if [ -f "$model" ]; then
        size=$(du -h "$model" | cut -f1)
        echo "   ✅ $(basename $model) (${size})"
    else
        echo "   ❌ $(basename $model) - NÃO ENCONTRADO"
    fi
done

echo ""
echo "📂 Banco de Dados : ${SQLITE_PATH}"
echo "🖼️  Pasta de Frames: ${FRAMES_DIR}"
echo "🌐 Acesso Local   : http://localhost:8000"
echo "=========================================================="

# 12. Entra na pasta do serviço
cd "${SERVICE_DIR}"

# 13. Inicia a aplicação
VENV_UVICORN="${VENV_DIR}/bin/uvicorn"
if [ ! -f "$VENV_UVICORN" ]; then
    echo "❌ Erro: Uvicorn não encontrado. Reinstale as dependências."
    exit 1
fi

echo "🚀 Iniciando servidor..."
exec "$VENV_UVICORN" main:app --host 0.0.0.0 --port 8000 --reload