from app.domain.detector import Detector
from app.domain.repositories import DetectionRepositoryInterface
from app.domain.rules import detect_non_compliance

class InferenceService:
    def __init__(self, detector: Detector, repository: DetectionRepositoryInterface):
        self.detector = detector
        self.repo = repository

    def run(self, image):
        results = self.detector.predict(image)

        detections = detect_non_compliance(results)

        if detections:
            self.repo.save_many(detections)

        return detections