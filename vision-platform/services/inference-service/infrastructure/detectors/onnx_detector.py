import cv2
import numpy as np
import onnxruntime as ort

from core.settings import settings


class ONNXDetector:
    """
    Detector genérico baseado em ONNX Runtime.

    Realiza pré-processamento (resize → normalização → CHW) e executa
    a inferência. O pós-processamento é responsabilidade do caller
    (ex: `postprocess_helmet` em `helmet_worker.py`).
    """

    def __init__(self) -> None:
        try:
            self.session = ort.InferenceSession(
                settings.MODEL_PATH,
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
        resized = cv2.resize(frame, (settings.INPUT_WIDTH, settings.INPUT_HEIGHT))
        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))   # HWC → CHW
        tensor = np.expand_dims(tensor, axis=0)    # → [1, C, H, W]
        return tensor

    def predict(self, frame: np.ndarray) -> list:
        """
        Executa inferência ONNX e retorna as saídas brutas do modelo.
        """
        if self.session is None:
            # Mock de saída do modelo YOLOv8 para o helmet_worker não quebrar (batch_size=1, num_classes+4=6, num_anchors=8400)
            mock_out = np.zeros((1, 6, 8400), dtype=np.float32)
            # Coloca uma detecção falsa com confiança baixa
            mock_out[0, 4, 0] = 0.3
            return [mock_out]
        
        tensor = self.preprocess(frame)
        return self.session.run(None, {self.input_name: tensor})