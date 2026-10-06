import time
import logging

import numpy as np

from infrastructure.detectors.onnx_detector import ONNXDetector
from core.settings import settings

logger = logging.getLogger(__name__)

# Classes do modelo de cinto de segurança
SEATBELT_CLASS_NAMES: dict[int, str] = {
    0: "person_without_seatbelt",
    1: "person_with_seatbelt",
}

SEATBELT_CATEGORY_MAP: dict[str, str] = {
    "person_with_seatbelt":    "seatbelt_ok",
    "person_without_seatbelt": "seatbelt_violation",
}


def postprocess_seatbelt(outputs: list, conf_threshold: float) -> list[dict]:
    """
    Converte saída ONNX do modelo de cinto de segurança em detecções estruturadas.

    O modelo segue o mesmo formato do helmet_worker:
      saída shape: [1, num_classes+4, num_anchors]  →  transposta para [num_anchors, num_classes+4]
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

        label = SEATBELT_CLASS_NAMES.get(class_id, str(class_id))
        category = SEATBELT_CATEGORY_MAP.get(label, "other")

        cx, cy, w, h = bbox_raw
        x1 = max(0.0, min(1.0, float((cx - w / 2) / settings.SEATBELT_INPUT_WIDTH)))
        y1 = max(0.0, min(1.0, float((cy - h / 2) / settings.SEATBELT_INPUT_HEIGHT)))
        x2 = max(0.0, min(1.0, float((cx + w / 2) / settings.SEATBELT_INPUT_WIDTH)))
        y2 = max(0.0, min(1.0, float((cy + h / 2) / settings.SEATBELT_INPUT_HEIGHT)))

        detections.append({
            "label":      label,
            "category":   category,
            "confidence": round(confidence, 4),
            "bbox":       [x1, y1, x2, y2],
            "is_motorcycle": False,
        })

    return detections


def seatbelt_worker(vehicle_queue, detection_queue):
    """
    Worker de cinto de segurança — Etapa 3b do pipeline multi-model.

    Recebe frames que já foram identificados como contendo veículos (carros, ônibus, caminhões)
    pelo primary_worker. Executa o modelo customizado de detecção de cinto de segurança e
    envia resultados para detection_queue com source_model='seatbelt'.

    O frame NÃO é re-salvo aqui (já foi salvo pelo persistence_worker com o mesmo frame_id).
    """
    detector = ONNXDetector(
        model_path=settings.SEATBELT_MODEL_PATH,
        input_width=settings.SEATBELT_INPUT_WIDTH,
        input_height=settings.SEATBELT_INPUT_HEIGHT,
    )

    logger.info("[SEATBELT] Worker iniciado com modelo de cinto de segurança.")

    while True:
        try:
            item = vehicle_queue.get()

            frame: np.ndarray = item["frame"]
            frame_id: str     = item["frame_id"]
            camera_id: str    = item["camera_id"]
            timestamp: float  = item["timestamp"]

            start = time.time()
            raw_outputs = detector.predict(frame)
            latency_ms = round((time.time() - start) * 1000, 2)

            detections = postprocess_seatbelt(
                raw_outputs,
                conf_threshold=settings.CONFIDENCE_THRESHOLD,
            )

            if not detections:
                del frame
                continue

            # Envia para persistência SEM o frame (já salvo pelo primary)
            payload = {
                "frame_id":     frame_id,
                "frame":        None,      # não re-salva
                "detections":   detections,
                "count":        len(detections),
                "latency_ms":   latency_ms,
                "timestamp":    timestamp,
                "camera_id":    camera_id,
                "source_model": "seatbelt",
            }

            if detection_queue.full():
                try:
                    detection_queue.get_nowait()
                except Exception:
                    pass
            detection_queue.put_nowait(payload)

            del frame

        except Exception as e:
            logger.error("[SEATBELT] Erro: %s", e)
            time.sleep(1)
