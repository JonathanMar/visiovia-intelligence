"""Escolha do dispositivo de inferência do ONNX Runtime (GPU NVIDIA ou CPU).

INFERENCE_DEVICE:
  * ``auto`` (padrão): usa CUDA se o onnxruntime-gpu e o driver estiverem disponíveis,
    senão cai para CPU sem erro;
  * ``cuda``: exige CUDA (CPU continua como reserva para operadores não suportados);
  * ``cpu``: só CPU (resultados de referência do TCC).
"""

from __future__ import annotations

import logging
from functools import lru_cache

import onnxruntime as ort

from core.settings import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _cuda_available() -> bool:
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    preload = getattr(ort, "preload_dlls", None)  # carrega cuDNN/cuBLAS dos pacotes nvidia-* do pip
    if preload is not None:
        try:
            preload()
        except Exception as exc:  # pragma: no cover - depende do ambiente
            logger.warning("onnxruntime.preload_dlls falhou: %s", exc)
    return True


def execution_providers() -> list:
    device = str(getattr(settings, "INFERENCE_DEVICE", "auto")).lower()
    if device == "cpu" or not _cuda_available():
        return ["CPUExecutionProvider"]
    return [
        ("CUDAExecutionProvider", {"device_id": int(getattr(settings, "CUDA_DEVICE_ID", 0))}),
        "CPUExecutionProvider",
    ]


def create_session(model_path: str) -> ort.InferenceSession:
    session = ort.InferenceSession(model_path, providers=execution_providers())
    logger.info("ONNX %s em %s", model_path, session.get_providers()[0])
    return session


def active_device(session) -> str:
    try:
        return "cuda" if session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
    except Exception:
        return "cpu"
