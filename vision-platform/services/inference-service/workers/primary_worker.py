import time
import logging

from core.retry import ExponentialBackoff
from infrastructure.detectors.coco_detector import COCODetector
from infrastructure.storage.frame_storage import generate_frame_id
from core.settings import settings

logger = logging.getLogger(__name__)


def _compute_counts(detections: list[dict]) -> dict:
    """
    Agrega detecções COCO em contagens por categoria.

    Returns:
        Dict com chaves: persons, vehicles, motorcycles, animals, others, total.
    """
    counts: dict[str, int] = {
        "persons":     0,
        "vehicles":    0,
        "motorcycles": 0,
        "animals":     0,
        "others":      0,
    }
    for det in detections:
        cat = det.get("category", "other")
        if cat == "person":
            counts["persons"] += 1
        elif cat == "vehicle":
            counts["vehicles"] += 1
        elif cat == "motorcycle":
            counts["motorcycles"] += 1
        elif cat == "animal":
            counts["animals"] += 1
        else:
            counts["others"] += 1
    counts["total"] = len(detections)
    return counts


def primary_worker(frame_queue, moto_queue, detection_queue):
    """
    Worker principal — Etapa 1 do pipeline dual-model.

    1. Captura frames da frame_queue
    2. Aplica FRAME_SKIP para controle de FPS de inferência
    3. Executa YOLOv8n COCO → detecta pessoas, veículos, motos, animais
    4. Envia snapshot de contagens para detection_queue (salvo como FrameSnapshotModel)
    5. Envia detecções individuais para detection_queue (salvo como DetectionModel)
    6. Se moto detectada → envia frame para moto_queue (helmet_worker)
    """
    backoff = ExponentialBackoff(base=0.5, cap=30.0, logger=logger, context="PRIMARY")
    detector = COCODetector()
    frame_count = 0

    logger.info("[PRIMARY] Worker iniciado com modelo COCO.")

    while True:
        try:
            frame = frame_queue.get()
            frame_count += 1

            if frame_count % settings.FRAME_SKIP != 0:
                continue

            frame_id = generate_frame_id()
            start = time.time()
            detections = detector.detect(frame)
            latency_ms = round((time.time() - start) * 1000, 2)

            backoff.reset()

            counts = _compute_counts(detections)
            has_motorcycle = any(d["is_motorcycle"] for d in detections)

            ts = time.time()

            # ── Snapshot de contagens (sempre enviado, mesmo sem detecções) ──
            # O persistence_worker cria um FrameSnapshotModel com este payload.
            snapshot_payload = {
                "type":       "snapshot",
                "frame_id":   frame_id,
                "frame":      frame,        # salvo junto ao snapshot
                "counts":     counts,
                "latency_ms": latency_ms,
                "timestamp":  ts,
                "camera_id":  settings.CAMERA_ID,
            }
            if detection_queue.full():
                try:
                    detection_queue.get_nowait()
                except Exception:
                    pass
            detection_queue.put_nowait(snapshot_payload)

            # ── Detecções individuais COCO (somente se existirem) ──
            if detections:
                coco_payload = {
                    "type":         "detection",
                    "frame_id":     frame_id,
                    "frame":        None,       # frame já vai no snapshot
                    "detections":   detections,
                    "count":        len(detections),
                    "latency_ms":   latency_ms,
                    "timestamp":    ts,
                    "camera_id":    settings.CAMERA_ID,
                    "source_model": "coco",
                }
                if detection_queue.full():
                    try:
                        detection_queue.get_nowait()
                    except Exception:
                        pass
                detection_queue.put_nowait(coco_payload)

            # ── Despacha para helmet_worker se moto detectada ──
            if has_motorcycle:
                moto_payload = {
                    "frame_id":  frame_id,
                    "frame":     frame,
                    "timestamp": ts,
                    "camera_id": settings.CAMERA_ID,
                }
                if moto_queue.full():
                    try:
                        moto_queue.get_nowait()
                    except Exception:
                        pass
                moto_queue.put_nowait(moto_payload)

            del frame

            logger.debug(
                "[PRIMARY] frame=%s | %d detecções | %.1fms | moto=%s",
                frame_id[:8], len(detections), latency_ms, has_motorcycle,
            )

        except Exception as e:
            backoff.wait(e)
