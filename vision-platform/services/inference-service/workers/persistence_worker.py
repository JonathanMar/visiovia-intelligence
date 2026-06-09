import time
import logging
from collections import deque
from datetime import datetime, timezone

from sqlalchemy import update

from core.retry import ExponentialBackoff
from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel, FrameSnapshotModel
from infrastructure.storage.frame_storage import save_frame, build_frame_path

logger = logging.getLogger(__name__)

# Cache local: frame_id → frame_path (evita re-salvar o mesmo frame)
_saved_frames: deque = deque(maxlen=500)
_saved_frame_paths: dict[str, str] = {}


def _get_or_save_frame(frame_id: str, frame, suffix: str = "") -> str | None:
    """
    Salva o frame se ainda não foi salvo para este frame_id.

    Args:
        frame_id: Identificador único do frame.
        frame:    Array NumPy do frame. Se None, retorna o caminho esperado.
        suffix:   Sufixo opcional para diferenciar frames de violação
                  (ex: "_violation") sem sobrescrever o frame original.

    Returns:
        Caminho absoluto do arquivo salvo, ou None em caso de falha.
    """
    cache_key = f"{frame_id}{suffix}"

    if cache_key in _saved_frame_paths:
        return _saved_frame_paths[cache_key]

    if frame is None:
        # Frame não fornecido: retorna o caminho onde deveria estar
        return build_frame_path(frame_id) if not suffix else None

    path = save_frame(frame, f"{frame_id}{suffix}")
    if path:
        if len(_saved_frames) == _saved_frames.maxlen:
            oldest = _saved_frames[0]
            _saved_frame_paths.pop(oldest, None)
        _saved_frames.append(cache_key)
        _saved_frame_paths[cache_key] = path

    return path


def _create_session():
    return SessionLocal()


def _handle_snapshot(db, item: dict) -> None:
    """
    Cria um FrameSnapshotModel com contagens do frame COCO.

    O frame é salvo junto ao snapshot para referência futura.
    O campo helmet_violations começa em 0 e pode ser atualizado
    quando o helmet_worker processar o mesmo frame_id.
    """
    frame_id  = item.get("frame_id")
    frame     = item.get("frame")
    counts    = item.get("counts", {})
    camera_id = item.get("camera_id", "unknown")
    ts        = item.get("timestamp", time.time())

    # Salva o frame do snapshot
    frame_path = _get_or_save_frame(frame_id, frame) if frame_id else None

    snapshot = FrameSnapshotModel(
        frame_id    = frame_id,
        timestamp   = datetime.fromtimestamp(ts, tz=timezone.utc).replace(tzinfo=None),
        camera_id   = camera_id,
        persons     = counts.get("persons", 0),
        vehicles    = counts.get("vehicles", 0),
        motorcycles = counts.get("motorcycles", 0),
        animals     = counts.get("animals", 0),
        others      = counts.get("others", 0),
        total       = counts.get("total", 0),
        helmet_violations = 0,
        frame_path  = frame_path,
        latency_ms  = item.get("latency_ms"),
    )
    db.merge(snapshot)   # upsert: garante idempotência se o frame_id já existir
    db.commit()

    logger.debug(
        "[PERSISTENCE] Snapshot | câmera=%s | pessoas=%d veículos=%d motos=%d animais=%d",
        camera_id,
        counts.get("persons", 0),
        counts.get("vehicles", 0),
        counts.get("motorcycles", 0),
        counts.get("animals", 0),
    )


def _handle_detection(db, item: dict) -> None:
    """
    Persiste detecções individuais (DetectionModel) e, no caso de
    violações de capacete (source_model='helmet'), atualiza o contador
    helmet_violations no FrameSnapshotModel do frame correspondente
    e salva o frame de evidência.
    """
    frame_id       = item.get("frame_id")
    frame          = item.get("frame")
    detections     = item.get("detections", [])
    camera_id      = item.get("camera_id", "unknown")
    source_model   = item.get("source_model", "unknown")
    is_violation   = item.get("frame_is_violation", False)
    violation_count = item.get("violation_count", 0)

    if not detections:
        return

    # Para violações, salva o frame com sufixo _violation (evidência separada)
    if is_violation and frame is not None and frame_id:
        violation_path = _get_or_save_frame(frame_id, frame, suffix="_violation")
    else:
        violation_path = None

    # Determina o frame_path para as detecções individuais
    frame_path = (
        violation_path
        if violation_path
        else (_get_or_save_frame(frame_id, frame) if frame_id else None)
    )

    # Persiste cada detecção individualmente
    for det in detections:
        record = DetectionModel(
            label        = det.get("label", "unknown"),
            category     = det.get("category"),
            confidence   = det.get("confidence", 0.0),
            bbox         = det.get("bbox", []),
            camera_id    = camera_id,
            source_model = source_model,
            frame_path   = frame_path,
        )
        db.add(record)

    # Atualiza helmet_violations no snapshot do frame
    if source_model == "helmet" and violation_count > 0 and frame_id:
        db.execute(
            update(FrameSnapshotModel)
            .where(FrameSnapshotModel.frame_id == frame_id)
            .values(
                helmet_violations=FrameSnapshotModel.helmet_violations + violation_count,
                # Salva o path da evidência no snapshot se ainda não tiver
                frame_path=violation_path or FrameSnapshotModel.frame_path,
            )
        )
        logger.info(
            "[PERSISTENCE] %d violação(ões) registrada(s) | frame=%s",
            violation_count, frame_id[:8],
        )

    db.commit()

    logger.debug(
        "[PERSISTENCE] %d detecção(ões) | modelo=%s | câmera=%s",
        len(detections), source_model, camera_id,
    )


def persistence_worker(detection_queue):
    """
    Worker de persistência — Etapa final do pipeline.

    Consome dois tipos de payload da detection_queue:

    type='snapshot' (do primary_worker):
        → Cria FrameSnapshotModel com contagens por categoria + frame JPEG.

    type='detection' (do primary_worker e helmet_worker):
        → Cria DetectionModel por detecção individual.
        → Se source_model='helmet' e há violação: salva frame de evidência
          e incrementa helmet_violations no snapshot correspondente.
    """
    backoff = ExponentialBackoff(base=1.0, cap=60.0, logger=logger, context="PERSISTENCE")
    db = _create_session()

    while True:
        try:
            item = detection_queue.get()
            payload_type = item.get("type", "detection")

            if payload_type == "snapshot":
                _handle_snapshot(db, item)
            else:
                _handle_detection(db, item)

            backoff.reset()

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
