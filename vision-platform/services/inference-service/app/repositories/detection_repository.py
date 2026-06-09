from sqlalchemy.orm import Session
from typing import List

from app.infra.models.detection_model import DetectionModel
from app.domain.repositories import DetectionRepositoryInterface
from shared.schemas.detection import Detection

class DetectionRepository(DetectionRepositoryInterface):
    def __init__(self, db: Session):
        self.db = db

    def save_many(self, detections: List[Detection], camera_id: str = None):
        db_objects = [
            DetectionModel(
                label=d.label,
                confidence=d.confidence,
                bbox=d.bbox,
                camera_id=camera_id
            )
            for d in detections
        ]

        try:
            self.db.add_all(db_objects)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def list_all(self):
        return self.db.query(DetectionModel).all()