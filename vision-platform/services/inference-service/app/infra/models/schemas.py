from pydantic import BaseModel
from typing import List

class Detection(BaseModel):
    confidence: float
    bbox: List[float]
    type: str

class PredictionResponse(BaseModel):
    detections: List[Detection]
    count: int
    alert: bool
    latency_ms: float