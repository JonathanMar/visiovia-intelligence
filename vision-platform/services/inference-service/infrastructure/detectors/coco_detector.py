import cv2
import numpy as np
import onnxruntime as ort

from infrastructure.detectors.ort_providers import create_session

from core.settings import settings

# ── Classes COCO relevantes para monitoramento de tráfego ─────────────────────
# Removemos airplane, boat, train que nunca aparecem em câmeras de rodovia
COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
    15: "cat",     # animais: regras de cachorro sem tutor e animal deixado no veículo
    16: "dog",
}

# Mapeamento label → categoria semântica
CATEGORY_MAP: dict[str, str] = {
    "person":        "person",
    "bicycle":       "vehicle",
    "car":           "vehicle",
    "motorcycle":    "motorcycle",
    "bus":           "vehicle",
    "truck":         "vehicle",
    "traffic light": "other",
    "stop sign":     "other",
    "cat":           "animal",
    "dog":           "animal",
}

# Threshold por classe — pessoas em rodovia exigem confiança maior
# para evitar falsos positivos com placas, sombras e postes
CLASS_THRESHOLDS: dict[int, float] = {
    0: 0.40,   # person
    1: 0.25,   # bicycle
    2: 0.25,   # car
    3: 0.25,   # motorcycle
    5: 0.25,   # bus
    7: 0.25,   # truck
    9: 0.40,   # traffic light
    11: 0.40,  # stop sign
    15: 0.40,  # cat
    16: 0.40,  # dog
}

# IDs que devem ser repassados para o detector de capacete
MOTORCYCLE_CLASS_IDS = {settings.MOTORCYCLE_CLASS}  # 3

# NMS IoU threshold — quanto sobreposição de bbox é tolerada antes de suprimir
NMS_IOU_THRESHOLD = 0.45


def _iou(box_a: list, box_b: list) -> float:
    """Calcula IoU entre dois bboxes no formato [x1, y1, x2, y2]."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter)


def _nms(detections: list[dict], iou_threshold: float) -> list[dict]:
    """
    Non-Maximum Suppression sobre lista de detecções.
    Remove caixas redundantes de mesma classe ordenando por confiança.
    """
    if not detections:
        return []

    # Ordena por confiança decrescente
    detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept = []
    suppressed = set()

    for i, det in enumerate(detections):
        if i in suppressed:
            continue
        kept.append(det)
        for j in range(i + 1, len(detections)):
            if j in suppressed:
                continue
            # Suprime somente mesma classe
            if detections[j]["class_id"] != det["class_id"]:
                continue
            if _iou(det["bbox"], detections[j]["bbox"]) > iou_threshold:
                suppressed.add(j)

    return kept


class COCODetector:
    """
    Detector geral baseado em YOLOv8n com pesos COCO.
    Filtra apenas as classes relevantes para monitoramento de tráfego
    e aplica NMS + thresholds por classe para maximizar precisão.
    """

    def __init__(self):
        try:
            self.session = create_session(settings.COCO_MODEL_PATH)
            self.input_name = self.session.get_inputs()[0].name
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                f"Modelo COCO não encontrado ({e}). Entrando em MOCK mode."
            )
            self.session = None
            self.input_name = None

        self.width = settings.COCO_INPUT_WIDTH
        self.height = settings.COCO_INPUT_HEIGHT
        # threshold global (fallback se a classe não tiver threshold próprio)
        self.conf_threshold = settings.COCO_CONFIDENCE_THRESHOLD

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Converte frame BGR OpenCV no tensor de entrada do YOLOv8 ONNX.
        Usa letterbox para preservar aspect ratio e evitar distorção.
        """
        h0, w0 = frame.shape[:2]
        target = self.width  # quadrado (640x640)

        # Calcula escala para caber sem distorção
        scale = min(target / h0, target / w0)
        nh, nw = int(h0 * scale), int(w0 * scale)

        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)  # YOLOv8 (Ultralytics) é treinado em RGB

        # Padding cinza para completar até 640x640
        padded = np.full((target, target, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = resized

        blob = padded.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))   # HWC → CHW
        blob = np.expand_dims(blob, axis=0)     # → [1, 3, 640, 640]

        # Salva metadados do letterbox para desnormalizar bboxes depois
        self._scale = scale
        self._pad_x = 0
        self._pad_y = 0
        self._orig_w = w0
        self._orig_h = h0

        return blob

    def postprocess(self, outputs: list) -> list[dict]:
        """
        YOLOv8 ONNX output: [1, 84, 8400]  (4 bbox + 80 classes)
        Aplica threshold por classe + NMS para máxima precisão.
        """
        raw = outputs[0]
        if raw.ndim == 3:
            raw = raw[0]   # → [84, 8400]
        raw = raw.T        # → [8400, 84]

        W, H = self.width, self.height
        scale = getattr(self, "_scale", 1.0)
        orig_w = getattr(self, "_orig_w", W)
        orig_h = getattr(self, "_orig_h", H)

        detections_raw = []
        relevant_ids = [i for i in COCO_CLASSES if i < raw.shape[1] - 4]
        if not relevant_ids:
            return []

        # Vetorizado (numpy): o laço Python por linha custava ~60 ms por quadro.
        # Mesma semântica do laço original: melhor classe entre as relevantes (empate = a
        # primeira), limiar por classe, conversão do letterbox e descarte de caixas
        # degeneradas; a ordem das linhas é preservada antes do NMS.
        rel = np.asarray(relevant_ids)
        scores = raw[:, 4 + rel]                       # [8400, n_relevantes]
        best_idx = scores.argmax(axis=1)
        best_conf = scores[np.arange(len(scores)), best_idx]
        best_id = rel[best_idx]
        thr = np.array([CLASS_THRESHOLDS.get(int(c), self.conf_threshold) for c in rel])[best_idx]
        keep = np.nonzero(best_conf >= thr)[0]
        if keep.size == 0:
            return []

        # float64 desde o início: no laço original, escalar float32 com int do Python era
        # promovido a float64 (numpy 1.x), e assim os resultados ficam idênticos.
        cx, cy, bw, bh = (raw[keep, k].astype(np.float64) for k in range(4))
        x1_px, y1_px = cx - bw / 2, cy - bh / 2
        x2_px, y2_px = cx + bw / 2, cy + bh / 2
        x1 = np.clip(x1_px / (orig_w * scale), 0.0, 1.0)
        y1 = np.clip(y1_px / (orig_h * scale), 0.0, 1.0)
        x2 = np.clip(x2_px / (orig_w * scale), 0.0, 1.0)
        y2 = np.clip(y2_px / (orig_h * scale), 0.0, 1.0)
        ok = ((x2 - x1) >= 0.005) & ((y2 - y1) >= 0.005)

        for k in np.nonzero(ok)[0]:
            cid = int(best_id[keep[k]])
            label = COCO_CLASSES[cid]
            detections_raw.append({
                "class_id":     cid,
                "label":        label,
                "category":     CATEGORY_MAP.get(label, "other"),
                "confidence":   round(float(best_conf[keep[k]]), 4),
                "bbox":         [float(x1[k]), float(y1[k]), float(x2[k]), float(y2[k])],
                "is_motorcycle": cid in MOTORCYCLE_CLASS_IDS,
            })

        # Aplica NMS para eliminar detecções duplicadas
        return _nms(detections_raw, NMS_IOU_THRESHOLD)

    def detect(self, frame: np.ndarray) -> list[dict]:
        if self.session is None:
            # Sem modelo real: não inventa detecções em frames reais.
            # (O modo demo sintético deve chamar _synthetic_detect explicitamente.)
            return []
        blob = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: blob})
        return self.postprocess(outputs)
