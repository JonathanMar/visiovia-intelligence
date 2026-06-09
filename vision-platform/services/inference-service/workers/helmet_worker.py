import time
import logging

import numpy as np

from core.retry import ExponentialBackoff
from infrastructure.detectors.onnx_detector import ONNXDetector
from core.settings import settings

logger = logging.getLogger(__name__)

# Classes do modelo de capacete
HELMET_CLASS_NAMES: dict[int, str] = {
    0: "helmet",
    1: "no_helmet",
}

HELMET_CATEGORY_MAP: dict[str, str] = {
    "helmet":    "motorcycle",
    "no_helmet": "helmet_violation",
}


def postprocess_helmet(outputs: list, conf_threshold: float) -> list[dict]:
    """
    Converte saída ONNX do modelo de capacete em detecções estruturadas.

    Returns:
        Lista de dicts com label, category, confidence, bbox e is_motorcycle.
    """
    if not outputs or outputs[0] is None:
        return []

    raw = outputs[0]
    if raw.ndim == 3:
        raw = raw[0]
    raw = raw.T  # [num_anchors, num_classes+4]

    detections = []
    for row in raw:
        bbox_raw = row[:4]
        scores = row[4:]

        confidence = float(np.max(scores))
        class_id = int(np.argmax(scores))

        if confidence < conf_threshold:
            continue

        label = HELMET_CLASS_NAMES.get(class_id, str(class_id))
        category = HELMET_CATEGORY_MAP.get(label, "other")

        cx, cy, w, h = bbox_raw
        x1 = max(0.0, min(1.0, float((cx - w / 2) / settings.INPUT_WIDTH)))
        y1 = max(0.0, min(1.0, float((cy - h / 2) / settings.INPUT_HEIGHT)))
        x2 = max(0.0, min(1.0, float((cx + w / 2) / settings.INPUT_WIDTH)))
        y2 = max(0.0, min(1.0, float((cy + h / 2) / settings.INPUT_HEIGHT)))

        detections.append({
            "label":         label,
            "category":      category,
            "confidence":    round(confidence, 4),
            "bbox":          [x1, y1, x2, y2],
            "is_motorcycle": False,
        })

    return detections


def helmet_worker(moto_queue, detection_queue):
    """
    Worker de capacete — Etapa 2 do pipeline dual-model.

    Recebe frames identificados como contendo motos pelo primary_worker.
    Executa o modelo ONNX customizado de detecção de capacete.

    Comportamento por resultado:
    - Nenhuma detecção → descarta silenciosamente.
    - Apenas 'helmet' (com capacete) → envia sem frame (frame já foi salvo no snapshot).
    - Detecta 'no_helmet' (violação) → envia o frame real para que seja salvo
      como evidência da infração, e sinaliza o persistence_worker para
      atualizar o helmet_violations no FrameSnapshotModel correspondente.
    """
    backoff = ExponentialBackoff(base=0.5, cap=30.0, logger=logger, context="HELMET")
    detector = ONNXDetector()

    logger.info("[HELMET] Worker iniciado com modelo de capacete.")

    while True:
        try:
            item = moto_queue.get()

            frame: np.ndarray = item["frame"]
            frame_id: str     = item["frame_id"]
            camera_id: str    = item["camera_id"]
            timestamp: float  = item["timestamp"]

            start = time.time()
            raw_outputs = detector.predict(frame)
            latency_ms = round((time.time() - start) * 1000, 2)
            backoff.reset()

            detections = postprocess_helmet(
                raw_outputs,
                conf_threshold=settings.CONFIDENCE_THRESHOLD,
            )

            if not detections:
                del frame
                continue

            # Conta violações neste frame para decidir se salva o frame
            violation_count = sum(
                1 for d in detections if d["label"] == "no_helmet"
            )
            has_violation = violation_count > 0

            if has_violation:
                logger.warning(
                    "[HELMET] %d violação(ões) de capacete | frame=%s | câmera=%s",
                    violation_count, frame_id[:8], camera_id,
                )

            payload = {
                "type":            "detection",
                "frame_id":        frame_id,
                # Inclui o frame real APENAS quando há violação — garante que
                # a evidência seja salva separadamente com um nome único
                # (sufixo _violation) via persistence_worker.
                "frame":           frame if has_violation else None,
                "frame_is_violation": has_violation,
                "detections":      detections,
                "count":           len(detections),
                "violation_count": violation_count,
                "latency_ms":      latency_ms,
                "timestamp":       timestamp,
                "camera_id":       camera_id,
                "source_model":    "helmet",
            }

            if detection_queue.full():
                try:
                    detection_queue.get_nowait()
                except Exception:
                    pass
            detection_queue.put_nowait(payload)

            del frame

        except Exception as e:
            logger.error("[HELMET] Erro: %s", e)
            backoff.wait(e)
