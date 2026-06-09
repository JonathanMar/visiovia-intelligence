import cv2
import numpy as np
import onnxruntime as ort

from core.settings import settings


class ONNXDetector:

    def __init__(self):

        self.session = ort.InferenceSession(
            settings.MODEL_PATH,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, frame):

        frame = cv2.resize(
            frame,
            (
                settings.INPUT_WIDTH,
                settings.INPUT_HEIGHT
            )
        )

        frame = frame.astype(np.float32) / 255.0

        frame = np.transpose(frame, (2, 0, 1))

        frame = np.expand_dims(frame, axis=0)

        return frame

    def predict(self, frame):

        tensor = self.preprocess(frame)

        outputs = self.session.run(
            None,
            {
                self.input_name: tensor
            }
        )

        return outputs