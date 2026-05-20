from pydantic import BaseModel
from shared.schemas.detection import Detection


class PredictionResponse(BaseModel):
    detections: list[Detection]
    count: int
    alert: bool
    latency_ms: float