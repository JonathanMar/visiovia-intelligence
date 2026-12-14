"""Configuração comum dos testes: `python -m pytest` na raiz já roda tudo (ver pyproject.toml)."""

import os
import sys

SERVICE = os.path.join(os.path.dirname(__file__), "..", "services", "inference-service")
if SERVICE not in sys.path:
    sys.path.insert(0, os.path.abspath(SERVICE))

# Os testes nunca usam câmera real nem sobem os processos de captura
os.environ.setdefault("RTSP_URL", "disabled://tests")
os.environ.setdefault("ENABLE_BACKGROUND_PIPELINE", "false")
