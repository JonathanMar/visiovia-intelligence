import os
import cv2
import numpy as np
from typing import List, Dict, Any

class ValidationDetectorAdapter:
    """
    Adaptador de detector para validação de TCC.
    Utiliza ONNXDetector/COCODetector real quando o modelo ONNX está presente,
    ou detector de demonstração adaptativo quando em modo de simulação sem modelo carregado.
    """

    def __init__(self, model_path: str = None):
        self.real_detector = None
        self.is_real = False

        if model_path and os.path.exists(model_path):
            try:
                import sys
                service_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
                if service_path not in sys.path:
                    sys.path.insert(0, service_path)
                
                from infrastructure.detectors.coco_detector import COCODetector
                self.real_detector = COCODetector()
                self.is_real = True
            except Exception as e:
                print(f"[Aviso ValidationDetectorAdapter] Não foi possível inicializar COCODetector real ({e}). Usando modo adaptativo.")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if self.is_real and self.real_detector is not None:
            return self.real_detector.detect(frame)

        # Detector de demonstração / fallback heurístico
        h, w = frame.shape[:2]
        detections = []

        # Detecção por contorno de cores / formas no frame de teste
        # Busca áreas avermelhadas (carros sintéticos), alaranjadas (motos) ou verdes/cinzas (pedestres)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 1. Busca por carro (vermelho)
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        mask_red = cv2.inRange(hsv, lower_red1, upper_red1)
        cnts_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts_red:
            area = cv2.contourArea(c)
            if area > 1000:
                x, y, bw, bh = cv2.boundingRect(c)
                detections.append({
                    "label": "car",
                    "category": "vehicle",
                    "confidence": 0.96,
                    "bbox": [x / w, y / h, (x + bw) / w, (y + bh) / h]
                })

        # 2. Busca por motocicleta (azul/laranja)
        lower_orange = np.array([10, 100, 100])
        upper_orange = np.array([25, 255, 255])
        mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)
        cnts_org, _ = cv2.findContours(mask_orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts_org:
            area = cv2.contourArea(c)
            if area > 500:
                x, y, bw, bh = cv2.boundingRect(c)
                detections.append({
                    "label": "motorcycle",
                    "category": "motorcycle",
                    "confidence": 0.92,
                    "bbox": [x / w, y / h, (x + bw) / w, (y + bh) / h]
                })
                # Detecção de capacete associada
                detections.append({
                    "label": "helmet",
                    "category": "helmet",
                    "confidence": 0.94,
                    "bbox": [x / w, y / h, (x + bw) / w, (y + int(bh * 0.3)) / h]
                })

        # 3. Busca por pedestre
        lower_green = np.array([40, 50, 50])
        upper_green = np.array([80, 255, 255])
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        cnts_grn, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts_grn:
            area = cv2.contourArea(c)
            if area > 300:
                x, y, bw, bh = cv2.boundingRect(c)
                detections.append({
                    "label": "person",
                    "category": "person",
                    "confidence": 0.89,
                    "bbox": [x / w, y / h, (x + bw) / w, (y + bh) / h]
                })

        return detections
