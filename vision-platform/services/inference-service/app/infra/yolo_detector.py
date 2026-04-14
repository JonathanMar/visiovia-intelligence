from ultralytics import YOLO
import torch
from app.domain.detector import Detector


class YOLODetector(Detector):
    def __init__(self, model_path: str):
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(model_path)

    def predict(self, image):
        return self.model(image, device=self.device, verbose=False)