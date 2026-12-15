# VisioVia Intelligence — imagem do painel/API (CPU).
#
#   docker compose up --build          (ver docker-compose.yml e docs/INSTALACAO.md)
#
# A imagem reproduz o layout do repositório (core/settings.py acha models_local/ e validacao/
# a partir dele). Os modelos NÃO entram na imagem: a pasta models_local/ é montada como volume.
FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg: captura RTSP em segundo plano; libgl/libglib: OpenCV
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/visiovia
COPY vision-platform/services/inference-service/requirements.txt vision-platform/services/inference-service/requirements.txt
RUN pip install -r vision-platform/services/inference-service/requirements.txt

COPY vision-platform/services/inference-service vision-platform/services/inference-service
COPY validacao validacao
COPY models_local/manifest.json models_local/plugins.example.json models_local/README.md models_local/
COPY scripts/download_models.py scripts/gerenciar_usuarios.py scripts/configurar.py scripts/

# Usuário sem privilégios; /data guarda o banco, as imagens e as zonas desenhadas no painel
RUN useradd --create-home --uid 10001 visiovia \
 && mkdir -p /data/frames /data/uploads \
 && chown -R visiovia:visiovia /data /opt/visiovia/models_local /opt/visiovia/validacao
USER visiovia

ENV ENABLE_BACKGROUND_PIPELINE=false \
    ALLOW_SYNTHETIC_DEMO=false \
    RTSP_URL=disabled://no-camera \
    SQLITE_PATH=/data/visiovia.db \
    FRAMES_DIR=/data/frames \
    UPLOAD_DIR=/data/uploads \
    ZONES_PATH=/data/zonas.json \
    CAMPUS_LOCATIONS_PATH=/data/locais_campus.json \
    VISIOVIA_DOCKER=1 \
    PYTHONPATH=/opt/visiovia/vision-platform/services/inference-service

WORKDIR /opt/visiovia/vision-platform/services/inference-service
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
