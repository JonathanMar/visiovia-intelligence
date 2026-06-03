import os
import uuid
import logging
from datetime import datetime

import cv2
import numpy as np

from core.settings import settings

logger = logging.getLogger(__name__)


def build_frame_path(frame_id: str) -> str:
    """Retorna o caminho absoluto onde o frame será salvo."""
    date_str = datetime.utcnow().strftime("%Y-%m-%d")
    directory = os.path.join(settings.FRAMES_DIR, date_str)
    return os.path.join(directory, f"{frame_id}.jpg")


def save_frame(frame: np.ndarray, frame_id: str) -> str | None:
    """
    Salva o frame como JPEG no diretório de armazenamento.

    Returns:
        Caminho absoluto do arquivo salvo, ou None em caso de falha.
    """
    if not settings.SAVE_FRAMES:
        return None

    try:
        path = build_frame_path(frame_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        encode_params = [cv2.IMWRITE_JPEG_QUALITY, settings.FRAME_JPEG_QUALITY]
        success, buffer = cv2.imencode(".jpg", frame, encode_params)

        if not success:
            logger.warning("[STORAGE] Falha ao codificar frame %s", frame_id)
            return None

        with open(path, "wb") as f:
            f.write(buffer.tobytes())

        return path

    except Exception as e:
        logger.error("[STORAGE] Erro ao salvar frame %s: %s", frame_id, e)
        return None


def generate_frame_id() -> str:
    return str(uuid.uuid4())
