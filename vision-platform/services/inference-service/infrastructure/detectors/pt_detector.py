import numpy as np
import cv2

from core.settings import settings


class PTDetector:
    """
    Detector baseado em Ultralytics YOLO (PyTorch) para modelos .pt.
    
    Carrega modelos YOLOv8/YOLOv11 treinados e executa inferência direta.
    """

    def __init__(
        self,
        model_path: str | None = None,
        input_width: int | None = None,
        input_height: int | None = None,
        conf_threshold: float = 0.25,
    ) -> None:
        from core.settings import settings as s

        self.model_path = model_path or s.MODEL_PATH
        self.input_width = input_width or s.INPUT_WIDTH
        self.input_height = input_height or s.INPUT_HEIGHT
        self.conf_threshold = conf_threshold

        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            logger = __import__('logging').getLogger(__name__)
            logger.info(f"[PTDetector] Modelo carregado: {self.model_path}")
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Modelo .pt não encontrado ({e}). Entrando em MOCK mode.")
            self.model = None

    def predict(self, frame: np.ndarray) -> list:
        """
        Executa inferência e retorna saída no formato compatível com postprocess_helmet/seatbelt.
        
        Formato de saída: [batch, num_classes+4, num_anchors]
        """
        if self.model is None:
            # Mock para não quebrar o pipeline
            mock_out = np.zeros((1, 6, 8400), dtype=np.float32)
            mock_out[0, 4, 0] = 0.85
            mock_out[0, 5, 0] = 0.10
            mock_out[0, :4, 0] = [0.5, 0.5, 0.3, 0.4]
            mock_out[0, 4, 1] = 0.15
            mock_out[0, 5, 1] = 0.82
            mock_out[0, :4, 1] = [0.7, 0.3, 0.2, 0.35]
            return [mock_out]

        # Ultralytics YOLO predict
        results = self.model.predict(
            frame,
            imgsz=(self.input_height, self.input_width),
            conf=self.conf_threshold,
            verbose=False,
        )

        # Converte para formato compatível: [1, num_classes+4, num_anchors]
        # Precisamos reconstruir a matriz de anchors
        if not results or len(results[0].boxes) == 0:
            return [np.zeros((1, 6, 8400), dtype=np.float32)]

        boxes = results[0].boxes
        num_classes = len(self.model.names)
        num_anchors = 8400  # YOLO padrão
        
        # Cria matriz de saída
        output = np.zeros((1, num_classes + 4, num_anchors), dtype=np.float32)
        
        for i, box in enumerate(boxes):
            if i >= num_anchors:
                break
                
            # bbox em formato xywh normalizado [0-1]
            xywh = box.xywhn[0].cpu().numpy()  # [cx, cy, w, h]
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            
            # Preenche scores (classes)
            output[0, 4 + cls, i] = conf
            # Preenche bbox (cx, cy, w, h) - já normalizado pelo Ultralytics
            output[0, :4, i] = xywh

        return [output]