import os
import uuid
import logging
from datetime import datetime

import cv2
import numpy as np

from core.settings import settings

logger = logging.getLogger(__name__)


def _frames_root() -> str:
    root = settings.FRAMES_DIR
    try:
        os.makedirs(root, exist_ok=True)
        test = os.path.join(root, ".wtest")
        with open(test, "w") as f: f.write("ok")
        os.remove(test)
        return root
    except Exception:
        # fallback local (ambiente dev/TCC sem /data)
        fallback = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "frames")
        os.makedirs(fallback, exist_ok=True)
        return fallback


def build_frame_path(frame_id: str) -> str:
    """Retorna o caminho absoluto onde o frame será salvo."""
    date_str = datetime.utcnow().strftime("%Y-%m-%d")
    directory = os.path.join(_frames_root(), date_str)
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


# ── Imagem original e gabarito ao lado do snapshot anotado ───────────────
# O snapshot <id>.jpg tem as caixas desenhadas; para montar conjuntos de teste
# precisamos da imagem limpa (<id>_orig.jpg) e, quando a imagem vem de um dataset
# rotulado, do rótulo YOLO original (<id>_gt.txt).

def original_path_for(frame_path: str) -> str:
    return os.path.splitext(frame_path)[0] + "_orig.jpg"


def gt_label_path_for(frame_path: str) -> str:
    return os.path.splitext(frame_path)[0] + "_gt.txt"


def save_original(frame: np.ndarray, frame_path: str | None, quality: int = 95) -> str | None:
    """Salva a imagem sem anotações ao lado do snapshot. Devolve o caminho ou None."""
    if not frame_path:
        return None
    try:
        path = original_path_for(frame_path)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        return path
    except Exception as e:
        logger.error("[STORAGE] Erro ao salvar original de %s: %s", frame_path, e)
        return None


def save_gt_label(src_label: str | None, frame_path: str | None) -> str | None:
    """Copia o rótulo YOLO do dataset (gabarito) para junto do snapshot."""
    if not src_label or not frame_path or not os.path.isfile(src_label):
        return None
    import shutil
    dst = gt_label_path_for(frame_path)
    shutil.copyfile(src_label, dst)
    return dst
