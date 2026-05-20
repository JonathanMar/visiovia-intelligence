from sqlalchemy.orm import Session
from typing import List
import logging

from app.infra.models.detection_model import DetectionModel
from app.domain.repositories import DetectionRepositoryInterface
from shared.schemas.detection import Detection

logger = logging.getLogger(__name__)

class DetectionRepository(DetectionRepositoryInterface):
    def __init__(self, db: Session):
        self.db = db

    def save_many(self, detections: List[Detection], camera_id: str = None):
        if not detections:
            return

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

            logger.info(f"[DB] Saved batch: {len(db_objects)} detections")

        except Exception as e:
            logger.exception("[DB] Error saving detections")
            self.db.rollback()
            raise e