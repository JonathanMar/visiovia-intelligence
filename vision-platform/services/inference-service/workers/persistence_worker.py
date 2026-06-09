import time
import logging
from collections import deque

from core.retry import ExponentialBackoff
from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel
from infrastructure.storage.frame_storage import save_frame, build_frame_path

logger = logging.getLogger(__name__)

# Cache local: frame_id → frame_path (evita re-salvar o mesmo frame)
# Mantém apenas os últimos 500 frame_ids para limitar memória
_saved_frames: deque = deque(maxlen=500)
_saved_frame_paths: dict[str, str] = {}


def _get_or_save_frame(frame_id: str, frame) -> str | None:
    """
    Salva o frame se ainda não foi salvo para este frame_id.
    Retorna o caminho do frame salvo (ou None se SAVE_FRAMES=False).
    """
    if frame_id in _saved_frame_paths:
        return _saved_frame_paths[frame_id]

    if frame is None:
        # Frame não fornecido: tenta usar caminho baseado no frame_id
        return build_frame_path(frame_id)

    path = save_frame(frame, frame_id)
    if path:
        if len(_saved_frames) == _saved_frames.maxlen:
            # Remove entrada mais antiga do dict
            oldest = _saved_frames[0]
            _saved_frame_paths.pop(oldest, None)
        _saved_frames.append(frame_id)
        _saved_frame_paths[frame_id] = path

    return path


def _create_session():
    return SessionLocal()


def persistence_worker(detection_queue):
    """
    Worker de persistência — Etapa final do pipeline.

    Consome payloads da detection_queue, salva frames JPEG no disco
    e persiste cada detecção individualmente no SQLite.
    Reconecta automaticamente em caso de falha na sessão.
    """
    backoff = ExponentialBackoff(base=1.0, cap=60.0, logger=logger, context="PERSISTENCE")
    db = _create_session()

    while True:
        try:
            item = detection_queue.get()

            frame_id = item.get("frame_id")
            frame = item.get("frame")
            detections = item.get("detections", [])
            camera_id = item.get("camera_id", "unknown")
            source_model = item.get("source_model", "unknown")

            if not detections:
                continue

            # Salva frame (ou recupera path já salvo)
            frame_path = _get_or_save_frame(frame_id, frame) if frame_id else None

            for det in detections:
                record = DetectionModel(
                    label=det.get("label", "unknown"),
                    category=det.get("category"),
                    confidence=det.get("confidence", 0.0),
                    bbox=det.get("bbox", []),
                    camera_id=camera_id,
                    source_model=source_model,
                    frame_path=frame_path,
                )
                db.add(record)

            db.commit()

            backoff.reset()

            logger.debug(
                "[PERSISTENCE] %d detecção(ões) | modelo=%s | câmera=%s",
                len(detections), source_model, camera_id,
            )

        except Exception as e:
            logger.error("[PERSISTENCE] Erro: %s", e)
            try:
                db.rollback()
            except Exception:
                pass
            try:
                db.close()
            except Exception:
                pass
            backoff.wait(e)
            db = _create_session()
