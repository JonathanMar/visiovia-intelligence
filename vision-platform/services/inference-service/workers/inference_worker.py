import time
import gc

import numpy as np

from infrastructure.detectors.onnx_detector import ONNXDetector
from core.settings import settings


# Mapeamento de índice de classe para rótulo.
# Ajuste conforme as classes do seu modelo treinado.
CLASS_NAMES = {
    0: "helmet",
    1: "no_helmet",
}


def postprocess(
    outputs: list,
    conf_threshold: float = None,
    input_width: int = None,
    input_height: int = None,
) -> list[dict]:
    """
    Converte o output bruto do ONNX (YOLOv8) em uma lista de detecções
    estruturadas com label, confidence e bbox normalizada.

    Formato de saída do YOLOv8 ONNX:
        Tensor shape: [1, num_classes + 4, num_detections]
        Colunas: [cx, cy, w, h, class_0_score, class_1_score, ...]

    Returns:
        Lista de dicts: {"label": str, "confidence": float, "bbox": [x1,y1,x2,y2]}
    """
    conf_threshold = conf_threshold or settings.CONFIDENCE_THRESHOLD
    input_width = input_width or settings.INPUT_WIDTH
    input_height = input_height or settings.INPUT_HEIGHT

    if not outputs or outputs[0] is None:
        return []

    raw = outputs[0]  # shape: [1, num_classes+4, num_detections]

    if raw.ndim == 3:
        raw = raw[0]  # shape: [num_classes+4, num_detections]

    # Transpõe para [num_detections, num_classes+4]
    raw = raw.T

    detections = []

    for row in raw:
        bbox_raw = row[:4]          # cx, cy, w, h (coordenadas absolutas no input)
        scores = row[4:]            # probabilidade por classe

        confidence = float(np.max(scores))
        class_id = int(np.argmax(scores))

        if confidence < conf_threshold:
            continue

        cx, cy, w, h = bbox_raw

        # Converte de coordenadas do input para [0,1]
        x1 = float((cx - w / 2) / input_width)
        y1 = float((cy - h / 2) / input_height)
        x2 = float((cx + w / 2) / input_width)
        y2 = float((cy + h / 2) / input_height)

        # Limita ao intervalo [0, 1]
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))

        label = CLASS_NAMES.get(class_id, str(class_id))

        detections.append({
            "label": label,
            "confidence": round(confidence, 4),
            "bbox": [x1, y1, x2, y2],
        })

    return detections


def inference_worker(frame_queue, detection_queue):
    """
    Processo de inferência: consome frames da frame_queue,
    executa o detector ONNX e envia detecções estruturadas
    para a detection_queue.
    """
    detector = ONNXDetector()

    while True:
        try:
            frame = frame_queue.get()

            start = time.time()
            raw_outputs = detector.predict(frame)
            latency_ms = (time.time() - start) * 1000

            detections = postprocess(raw_outputs)

            payload = {
                "detections": detections,
                "count": len(detections),
                "alert": len(detections) > 0,
                "latency_ms": round(latency_ms, 2),
                "timestamp": time.time(),
                "camera_id": settings.CAMERA_ID,
            }

            if detection_queue.full():
                try:
                    detection_queue.get_nowait()
                except Exception:
                    pass

            detection_queue.put_nowait(payload)

            del frame
            del raw_outputs
            gc.collect()

        except Exception as e:
            print(f"[INFERENCE] Erro: {e}")
            time.sleep(1)
