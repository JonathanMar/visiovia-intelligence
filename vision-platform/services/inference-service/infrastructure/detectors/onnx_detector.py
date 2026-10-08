import cv2
import numpy as np
import onnxruntime as ort


class ONNXDetector:
    """
    Detector genérico baseado em ONNX Runtime.

    Realiza pré-processamento (resize → normalização → CHW) e executa
    a inferência. O pós-processamento é responsabilidade do caller
    (ex: `postprocess_helmet` em `helmet_worker.py`).
    """

    def __init__(
        self,
        model_path: str | None = None,
        input_width: int | None = None,
        input_height: int | None = None,
    ) -> None:
        from core.settings import settings

        model_path = model_path or settings.MODEL_PATH
        input_width = input_width or settings.INPUT_WIDTH
        input_height = input_height or settings.INPUT_HEIGHT

        self.input_width = input_width
        self.input_height = input_height

        try:
            self.session = ort.InferenceSession(
                model_path,
                providers=["CPUExecutionProvider"],
            )
            self.input_name: str = self.session.get_inputs()[0].name
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Modelo ONNX não encontrado ({e}). Entrando em MOCK mode.")
            self.session = None
            self.input_name = None

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Converte um frame BGR (H×W×3) no tensor de entrada do modelo (1×C×H×W).

        Args:
            frame: Array NumPy em formato BGR, saído do OpenCV.

        Returns:
            Tensor float32 normalizado no intervalo [0, 1], shape [1, 3, H, W].
        """
        resized = cv2.resize(frame, (self.input_width, self.input_height))
        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))   # HWC → CHW
        tensor = np.expand_dims(tensor, axis=0)    # → [1, C, H, W]
        return tensor

    def predict(self, frame: np.ndarray) -> list:
        """
        Executa inferência ONNX e retorna as saídas brutas do modelo.
        """
        if self.session is None:
            # Mock de saída do modelo YOLOv8 (batch_size=1, num_classes+4=6, num_anchors=8400)
            # Classes: helmet=0, no_helmet=1 (ou seatbelt variants)
            # Retorna detecções com confiança alta para passar o threshold (0.5)
            mock_out = np.zeros((1, 6, 8400), dtype=np.float32)
            # Anchor 0: helmet / person_with_seatbelt (class 0) - alta confiança
            mock_out[0, 4, 0] = 0.85  # class 0 score
            mock_out[0, 5, 0] = 0.10  # class 1 score
            mock_out[0, :4, 0] = [0.5, 0.5, 0.3, 0.4]  # cx, cy, w, h (normalized)
            # Anchor 1: no_helmet / person_without_seatbelt (class 1) - alta confiança
            mock_out[0, 4, 1] = 0.15
            mock_out[0, 5, 1] = 0.82
            mock_out[0, :4, 1] = [0.7, 0.3, 0.2, 0.35]
            return [mock_out]

        tensor = self.preprocess(frame)
        return self.session.run(None, {self.input_name: tensor})