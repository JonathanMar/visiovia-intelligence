import cv2
import numpy as np
import onnxruntime as ort
import logging

from core.settings import settings

logger = logging.getLogger(__name__)


class RoadDetector:
    """
    Detector de região de pista/estrada usando segmentação ONNX ou fallback heurístico.
    
    Retorna:
    - road_mask: máscara binária da região da pista [H, W] 0-255
    - road_bbox: bbox normalizada [x1, y1, x2, y2] da região da pista
    - counting_line_roi: região próxima à linha de contagem para processamento prioritário
    """

    def __init__(self):
        self.session = None
        self.input_name = None
        self.width = settings.ROAD_INPUT_WIDTH
        self.height = settings.ROAD_INPUT_HEIGHT
        self.use_model = True

        try:
            self.session = ort.InferenceSession(
                settings.ROAD_MODEL_PATH,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name
            logger.info(f"[ROAD] Modelo de segmentação de pista carregado: {settings.ROAD_MODEL_PATH}")
        except Exception as e:
            logger.warning(f"[ROAD] Modelo não encontrado ({e}). Usando fallback heurístico.")
            self.use_model = False

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Prepara frame para inferência de segmentação."""
        resized = cv2.resize(frame, (self.width, self.height))
        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))  # HWC → CHW
        tensor = np.expand_dims(tensor, axis=0)    # → [1, 3, H, W]
        return tensor

    def postprocess_mask(self, output: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
        """
        Converte saída do modelo em máscara binária redimensionada para frame original.
        Assume saída [1, num_classes, H, W] ou [1, H, W] para segmentação binária.
        """
        if output.ndim == 4:
            # Multi-class: pega classe da pista (assumindo classe 1 = road)
            mask = output[0, 1] if output.shape[1] > 1 else output[0, 0]
        elif output.ndim == 3:
            mask = output[0]
        else:
            mask = output

        # Normaliza para 0-255
        mask = (mask * 255).astype(np.uint8)
        # Redimensiona para frame original
        mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        # Binariza
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return mask

    def _heuristic_road_mask(self, frame: np.ndarray) -> np.ndarray:
        """
        Fallback heurístico: detecta região inferior da imagem como pista.
        Baseado em: pista geralmente ocupa parte inferior, cor acinzentada, bordas horizontais.
        """
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # Região inferior (60-90% da altura) como pista provável
        y_start = int(h * 0.6)
        mask[y_start:h, :] = 255

        # Refinamento com detecção de cor (tons de cinza/asfalto)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Asfalto: baixa saturação, valor médio
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        low_sat = hsv[:, :, 1] < 50
        mid_val = (hsv[:, :, 2] > 40) & (hsv[:, :, 2] < 200)
        road_color = low_sat & mid_val

        # Combina região inferior com cor de asfalto
        mask = mask & road_color.astype(np.uint8) * 255

        # Morfologia para limpar ruído
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def _extract_road_bbox(self, mask: np.ndarray) -> list:
        """Extrai bbox da maior componente conectada da máscara da pista."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return [0.0, 0.5, 1.0, 1.0]  # fallback: metade inferior

        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        h_img, w_img = mask.shape

        # Normaliza para [0, 1]
        return [
            max(0.0, x / w_img),
            max(0.0, y / h_img),
            min(1.0, (x + w) / w_img),
            min(1.0, (y + h) / h_img),
        ]

    def _get_counting_line_roi(self, road_bbox: list, counting_line_y: float = 0.7) -> list:
        """
        Define ROI prioritária próxima à linha de contagem.
        counting_line_y: posição normalizada Y da linha de contagem (0=topo, 1=base)
        """
        x1, y1, x2, y2 = road_bbox
        road_h = y2 - y1

        # ROI: faixa de ±15% da altura da pista em torno da linha de contagem
        roi_y1 = max(y1, counting_line_y - 0.15 * road_h)
        roi_y2 = min(y2, counting_line_y + 0.15 * road_h)

        return [x1, roi_y1, x2, roi_y2]

    def detect(self, frame: np.ndarray, counting_line_y: float = 0.7) -> dict:
        """
        Detecta região da pista e ROI de contagem.
        
        Returns:
            dict com:
            - road_mask: máscara binária [H, W]
            - road_bbox: [x1, y1, x2, y2] normalizado
            - counting_line_roi: [x1, y1, x2, y2] normalizado
        """
        h, w = frame.shape[:2]

        if self.use_model and self.session is not None:
            try:
                tensor = self.preprocess(frame)
                outputs = self.session.run(None, {self.input_name: tensor})
                road_mask = self.postprocess_mask(outputs[0], h, w)
            except Exception as e:
                logger.error(f"[ROAD] Erro na inferência: {e}. Usando heurístico.")
                road_mask = self._heuristic_road_mask(frame)
        else:
            road_mask = self._heuristic_road_mask(frame)

        road_bbox = self._extract_road_bbox(road_mask)
        counting_roi = self._get_counting_line_roi(road_bbox, counting_line_y)

        return {
            "road_mask": road_mask,
            "road_bbox": road_bbox,
            "counting_line_roi": counting_roi,
        }

    def crop_to_road(self, frame: np.ndarray, road_bbox: list, padding: float = 0.05) -> np.ndarray:
        """Recorta frame para a região da pista com padding opcional."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = road_bbox

        # Converte para pixels
        x1_px = max(0, int(x1 * w) - int(w * padding))
        y1_px = max(0, int(y1 * h) - int(h * padding))
        x2_px = min(w, int(x2 * w) + int(w * padding))
        y2_px = min(h, int(y2 * h) + int(h * padding))

        crop = frame[y1_px:y2_px, x1_px:x2_px].copy()

        if crop.shape[0] < 64 or crop.shape[1] < 64:
            return frame.copy()

        return crop

    def crop_to_roi(self, frame: np.ndarray, roi_bbox: list) -> np.ndarray:
        """Recorta frame para ROI da linha de contagem."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = roi_bbox

        x1_px = max(0, int(x1 * w))
        y1_px = max(0, int(y1 * h))
        x2_px = min(w, int(x2 * w))
        y2_px = min(h, int(y2 * h))

        crop = frame[y1_px:y2_px, x1_px:x2_px].copy()

        if crop.shape[0] < 32 or crop.shape[1] < 32:
            return frame.copy()

        return crop