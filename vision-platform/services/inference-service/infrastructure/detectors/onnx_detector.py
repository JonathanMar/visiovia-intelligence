import logging
import os
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


class ONNXDetector:
    """
    Detector genérico baseado em ONNX Runtime.

    Preserva `preprocess()` e `predict()` (e `allow_mock=True` por padrão)
    para compatibilidade com consumidores existentes (`helmet_worker.py`).
    Consumidores estritos como o `seatbelt_worker.py` devem usar
    `allow_mock=False`, `validate_contract()` e `predict_with_metadata()`.
    """

    def __init__(
        self,
        model_path: str | None = None,
        input_width: int | None = None,
        input_height: int | None = None,
        allow_mock: bool = True,
        session: Any | None = None,
    ) -> None:
        from core.settings import settings

        self.model_path = model_path or settings.MODEL_PATH
        self.input_width = int(input_width or settings.INPUT_WIDTH)
        self.input_height = int(input_height or settings.INPUT_HEIGHT)
        self.allow_mock = allow_mock

        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(
                f"Dimensões de entrada inválidas: {self.input_width}x{self.input_height}"
            )

        self.session: Any | None = None
        self.input_name: str | None = None
        self.input_shape: list | tuple | None = None
        self.output_names: list[str] = []
        self.output_shapes: list[Any] = []

        if session is not None:
            self.session = session
            self._inspect_session(strict=not self.allow_mock)
            return

        try:
            self.session = ort.InferenceSession(
                self.model_path,
                providers=["CPUExecutionProvider"],
            )
            self._inspect_session(strict=not self.allow_mock)
        except Exception as e:
            self.session = None
            self.input_name = None
            if self.allow_mock:
                logger.warning(
                    "Modelo ONNX não encontrado (%s). Entrando em MOCK mode.",
                    e,
                )
                return
            if not os.path.isfile(self.model_path):
                raise FileNotFoundError(
                    f"Modelo ONNX não encontrado em '{self.model_path}'."
                ) from e
            raise RuntimeError(
                f"Falha ao carregar modelo ONNX '{self.model_path}': {e}"
            ) from e

    def _inspect_session(self, strict: bool = False) -> None:
        """Lê metadados da sessão ONNX e valida entrada quando `strict=True`."""
        inputs = self.session.get_inputs()
        if not inputs:
            raise ValueError("Modelo ONNX inválido: nenhuma entrada definida.")

        input_meta = inputs[0]
        self.input_name = input_meta.name
        self.input_shape = getattr(input_meta, "shape", None)

        outputs = self.session.get_outputs()
        if isinstance(outputs, (list, tuple)) and outputs:
            self.output_names = [o.name for o in outputs]
            self.output_shapes = [getattr(o, "shape", None) for o in outputs]

        if strict:
            self.validate_input_contract()

    def validate_input_contract(self) -> None:
        """Valida o shape de entrada declarado pelo modelo ONNX quando estático."""
        if self.session is None:
            if not self.allow_mock:
                raise RuntimeError("Sessão ONNX não inicializada.")
            return

        if not isinstance(self.input_shape, (list, tuple)):
            return

        if len(self.input_shape) != 4:
            raise ValueError(
                f"Contrato de entrada inválido: esperado tensor 4D [batch, 3, H, W], "
                f"recebido {self.input_shape}"
            )

        channels, exp_h, exp_w = (
            self.input_shape[1],
            self.input_shape[2],
            self.input_shape[3],
        )
        if isinstance(channels, int) and channels != 3:
            raise ValueError(
                f"Contrato de entrada inválido: esperado 3 canais RGB, recebido {channels}"
            )
        if isinstance(exp_h, int) and exp_h != self.input_height:
            raise ValueError(
                f"Contrato de entrada inválido: altura esperada {self.input_height}, "
                f"modelo exige {exp_h}"
            )
        if isinstance(exp_w, int) and exp_w != self.input_width:
            raise ValueError(
                f"Contrato de entrada inválido: largura esperada {self.input_width}, "
                f"modelo exige {exp_w}"
            )

    def validate_output_contract(
        self, expected_channels: int, expected_ndim: int = 3
    ) -> None:
        """Valida o shape de saída declarado pelo modelo ONNX quando estático."""
        if self.session is None:
            if not self.allow_mock:
                raise RuntimeError("Sessão ONNX não inicializada.")
            return

        if not self.output_shapes:
            return

        out_shape = self.output_shapes[0]
        if not isinstance(out_shape, (list, tuple)):
            return

        if len(out_shape) != expected_ndim:
            raise ValueError(
                f"Contrato de saída inválido: esperado {expected_ndim}D, recebido {out_shape}"
            )

        batch_dim = out_shape[0]
        if isinstance(batch_dim, int) and batch_dim != 1:
            raise ValueError(
                f"Contrato de saída inválido: esperado batch=1, recebido {out_shape}"
            )

        channels = out_shape[1]
        if isinstance(channels, int) and channels != expected_channels:
            raise ValueError(
                f"Contrato de saída inválido: esperado {expected_channels} canais "
                f"(4 bbox + classes), recebido {channels} em {out_shape}"
            )

    def preprocess_with_metadata(
        self,
        frame: np.ndarray,
        letterbox: bool = True,
        pad_value: int = 114,
        convert_bgr_to_rgb: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Pré-processamento isolado com BGR→RGB e letterbox opcional,
        retornando o tensor float32 [1, 3, input_H, input_W] e os metadados
        geométricos para reversão exata de coordenadas.
        """
        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[0] <= 0
            or frame.shape[1] <= 0
            or frame.shape[2] != 3
        ):
            raise ValueError("Frame de entrada inválido: esperado array BGR H×W×3 não vazio.")

        orig_h, orig_w = frame.shape[:2]
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if convert_bgr_to_rgb else frame

        if letterbox:
            scale = min(self.input_width / orig_w, self.input_height / orig_h)
            resized_w = max(1, min(self.input_width, int(round(orig_w * scale))))
            resized_h = max(1, min(self.input_height, int(round(orig_h * scale))))

            resized = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

            pad_x = (self.input_width - resized_w) // 2
            pad_y = (self.input_height - resized_h) // 2

            canvas = np.full(
                (self.input_height, self.input_width, 3),
                pad_value,
                dtype=np.uint8,
            )
            canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized

            scale_x = resized_w / orig_w
            scale_y = resized_h / orig_h
        else:
            canvas = cv2.resize(
                img,
                (self.input_width, self.input_height),
                interpolation=cv2.INTER_LINEAR,
            )
            pad_x = 0
            pad_y = 0
            resized_w = self.input_width
            resized_h = self.input_height
            scale_x = self.input_width / orig_w
            scale_y = self.input_height / orig_h

        tensor = canvas.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.ascontiguousarray(np.expand_dims(tensor, axis=0), dtype=np.float32)

        meta: dict[str, Any] = {
            "orig_h": orig_h,
            "orig_w": orig_w,
            "input_h": self.input_height,
            "input_w": self.input_width,
            "resized_h": resized_h,
            "resized_w": resized_w,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "scale_x": scale_x,
            "scale_y": scale_y,
            "letterbox": letterbox,
            "rgb": convert_bgr_to_rgb,
        }
        return tensor, meta

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Pré-processamento legado preservado para consumidores existentes (ex: `helmet_worker.py`).
        Converte um frame BGR (H×W×3) em tensor float32 [1, 3, H, W] via resize direto.
        """
        resized = cv2.resize(frame, (self.input_width, self.input_height))
        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)
        return tensor

    def _build_legacy_mock_output(self) -> list[np.ndarray]:
        """Mock legado preservado apenas quando `allow_mock=True`."""
        mock_out = np.zeros((1, 6, 8400), dtype=np.float32)
        mock_out[0, 4, 0] = 0.85
        mock_out[0, 5, 0] = 0.10
        mock_out[0, :4, 0] = [0.5, 0.5, 0.3, 0.4]
        mock_out[0, 4, 1] = 0.15
        mock_out[0, 5, 1] = 0.82
        mock_out[0, :4, 1] = [0.7, 0.3, 0.2, 0.35]
        return [mock_out]

    def _build_tensor_pixel_mock_output(self) -> list[np.ndarray]:
        """Mock explícito em pixels do tensor (usado apenas quando `allow_mock=True`)."""
        mock_out = np.zeros((1, 6, 8400), dtype=np.float32)
        mock_out[0, 4, 0] = 0.85
        mock_out[0, 5, 0] = 0.10
        mock_out[0, :4, 0] = [
            self.input_width * 0.5,
            self.input_height * 0.5,
            self.input_width * 0.3,
            self.input_height * 0.4,
        ]
        mock_out[0, 4, 1] = 0.15
        mock_out[0, 5, 1] = 0.82
        mock_out[0, :4, 1] = [
            self.input_width * 0.7,
            self.input_height * 0.3,
            self.input_width * 0.2,
            self.input_height * 0.35,
        ]
        return [mock_out]

    def predict_with_metadata(
        self,
        frame: np.ndarray,
        letterbox: bool = True,
        convert_bgr_to_rgb: bool = True,
    ) -> tuple[list, dict[str, Any]]:
        """Executa pré-processamento isolado com metadados e inferência ONNX."""
        tensor, meta = self.preprocess_with_metadata(
            frame,
            letterbox=letterbox,
            convert_bgr_to_rgb=convert_bgr_to_rgb,
        )
        if self.session is None:
            if not self.allow_mock:
                raise RuntimeError(
                    "Sessão ONNX não carregada e modo mock está desabilitado."
                )
            return self._build_tensor_pixel_mock_output(), meta

        outputs = self.session.run(None, {self.input_name: tensor})
        return outputs, meta

    def predict(self, frame: np.ndarray) -> list:
        """Executa inferência ONNX preservando contrato legado de consumidores existentes."""
        if self.session is None:
            if not self.allow_mock:
                raise RuntimeError(
                    "Sessão ONNX não carregada e modo mock está desabilitado."
                )
            return self._build_legacy_mock_output()

        tensor = self.preprocess(frame)
        return self.session.run(None, {self.input_name: tensor})