from abc import ABC, abstractmethod
from typing import List
from shared.schemas.detection import Detection

class DetectionRepositoryInterface(ABC):
    @abstractmethod
    def save_many(self, detections: List[Detection]):
        pass