import cv2
import numpy as np
import onnxruntime as ort

from core.settings import settings

# Classes COCO relevantes para monitoramento de tráfego
COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    11: "stop sign",
}

# Mapeamento label → categoria semântica
CATEGORY_MAP: dict[str, str] = {
    "person":     "person",
    "bicycle":    "vehicle",
    "car":        "vehicle",
    "motorcycle": "motorcycle",
    "bus":        "vehicle",
    "truck":      "vehicle",
    "traffic light": "other",
    "stop sign":  "other",
}

# IDs que devem ser repassados para o detector de capacete
MOTORCYCLE_CLASS_IDS = {settings.MOTORCYCLE_CLASS}  # 3


class COCODetector:
    """
    Detector geral baseado em YOLOv8n com pesos COCO.
    Filtra apenas as classes relevantes para monitoramento de tráfego.
    """

    def __init__(self):
        self.session = ort.InferenceSession(
            settings.COCO_MODEL_PATH,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.width = settings.COCO_INPUT_WIDTH
        self.height = settings.COCO_INPUT_HEIGHT
        self.conf_threshold = settings.COCO_CONFIDENCE_THRESHOLD

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame, (self.width, self.height))
        blob = resized.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))     # HWC → CHW
        blob = np.expand_dims(blob, axis=0)       # → [1, C, H, W]
        return blob

    def postprocess(self, outputs: list) -> list[dict]:
        """
        YOLOv8 ONNX output: [1, num_classes+4, num_anchors]
        Retorna lista de detecções com label, category, confidence, bbox [0-1].
        Filtra apenas classes relevantes (COCO_CLASSES).
        """
        raw = outputs[0]
        if raw.ndim == 3:
            raw = raw[0]
        raw = raw.T  # [num_anchors, num_classes+4]

        detections = []
        for row in raw:
            bbox_raw = row[:4]
            scores = row[4:]

            # Filtra apenas classes conhecidas
            relevant_ids = [i for i in COCO_CLASSES if i < len(scores)]
            if not relevant_ids:
                continue

            relevant_scores = scores[relevant_ids]
            best_local_idx = int(np.argmax(relevant_scores))
            confidence = float(relevant_scores[best_local_idx])

            if confidence < self.conf_threshold:
                continue

            class_id = relevant_ids[best_local_idx]
            label = COCO_CLASSES[class_id]
            category = CATEGORY_MAP.get(label, "other")

            cx, cy, w, h = bbox_raw
            x1 = max(0.0, min(1.0, float((cx - w / 2) / self.width)))
            y1 = max(0.0, min(1.0, float((cy - h / 2) / self.height)))
            x2 = max(0.0, min(1.0, float((cx + w / 2) / self.width)))
            y2 = max(0.0, min(1.0, float((cy + h / 2) / self.height)))

            detections.append({
                "class_id":  class_id,
                "label":     label,
                "category":  category,
                "confidence": round(confidence, 4),
                "bbox":      [x1, y1, x2, y2],
                "is_motorcycle": class_id in MOTORCYCLE_CLASS_IDS,
            })

        return detections

    def detect(self, frame: np.ndarray) -> list[dict]:
        blob = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: blob})
        return self.postprocess(outputs)
