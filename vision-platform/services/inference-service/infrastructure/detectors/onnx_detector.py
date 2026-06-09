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
        self.session = ort.InferenceSession(
            settings.MODEL_PATH,
            providers=["CPUExecutionProvider"],
        )
        self.input_name: str = self.session.get_inputs()[0].name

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

        Args:
            frame: Frame BGR em formato NumPy.

        Returns:
            Lista de arrays NumPy com os outputs do modelo (formato ONNX Raw).
        """
        tensor = self.preprocess(frame)
        return self.session.run(None, {self.input_name: tensor})