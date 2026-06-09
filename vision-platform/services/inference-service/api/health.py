"""
Rotas de health check — Liveness e Readiness probes.

/health/live  → Retorna 200 sempre que o processo está vivo.
               Usado por Kubernetes/Docker para decidir se reinicia o container.

/health/ready → Verifica se o serviço está pronto para receber tráfego:
               - Banco de dados SQLite acessível
               - Arquivo de modelo ONNX presente no disco
               Retorna 503 se qualquer verificação falhar.
"""

import os
import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from infrastructure.database.database import engine
from core.settings import settings

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health/live", tags=["Health"])
def liveness():
    """Liveness probe — o processo está vivo."""
    return {"status": "alive"}


@router.get("/health/ready", tags=["Health"])
def readiness():
    """
    Readiness probe — verifica se o serviço está pronto para receber tráfego.

    Checa:
    1. Conectividade com o banco de dados SQLite.
    2. Presença dos arquivos de modelo ONNX em disco.

    Returns 503 se qualquer verificação falhar.
    """
    errors: list[str] = []

    # ── 1. Banco de dados ───────────────────────────────────────────────────
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as e:
        msg = f"database: {e}"
        logger.warning("[READY] Falha na verificação do banco: %s", e)
        errors.append(msg)

    # ── 2. Modelos ONNX ─────────────────────────────────────────────────────
    for label, path in [
        ("helmet_model", settings.MODEL_PATH),
        ("coco_model", settings.COCO_MODEL_PATH),
    ]:
        if not os.path.isfile(path):
            msg = f"{label}: arquivo não encontrado em '{path}'"
            logger.warning("[READY] %s", msg)
            errors.append(msg)

    if errors:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "errors": errors},
        )

    return {"status": "ready"}
