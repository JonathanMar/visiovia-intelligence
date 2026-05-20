from ultralytics import YOLO
import torch


class YOLODetector:

    def __init__(self, model_path: str):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_path)

    def predict(self, image):
        with torch.no_grad():  # ✅ evita leak de memória
            return self.model.predict(
                source=image,
                device=self.device,
                verbose=False,
                conf=0.5,
                imgsz=640,
                half=True if "cuda" in self.device else False
            )