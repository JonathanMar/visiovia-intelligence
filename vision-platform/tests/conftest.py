"""
conftest.py — Configuração global de testes para vision-platform.

Adiciona o inference-service ao sys.path e configura variáveis de ambiente
mínimas para que Settings (pydantic-settings) não lance ValidationError
por RTSP_URL ausente em ambiente de CI/testes.
"""

import os
import sys

# Garante que o inference-service está no PYTHONPATH mesmo sem pytest.ini
_INFERENCE_SERVICE = os.path.join(
    os.path.dirname(__file__),
    "../services/inference-service",
)
if _INFERENCE_SERVICE not in sys.path:
    sys.path.insert(0, os.path.abspath(_INFERENCE_SERVICE))

# Variáveis de ambiente mínimas para instanciar Settings sem erro
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")
os.environ.setdefault("MODEL_PATH", "/tmp/test_helmet.onnx")
os.environ.setdefault("COCO_MODEL_PATH", "/tmp/test_coco.onnx")
