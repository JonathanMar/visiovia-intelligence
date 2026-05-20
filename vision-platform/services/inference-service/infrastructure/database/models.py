import uuid

from sqlalchemy import Column, String, Float, DateTime
from sqlalchemy.dialects.sqlite import JSON
from datetime import datetime

from infrastructure.database.database import Base


class DetectionModel(Base):

    __tablename__ = "detections"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))

    timestamp = Column(DateTime, default=datetime.utcnow)

    label = Column(String, nullable=False)

    confidence = Column(Float, nullable=False)

    bbox = Column(JSON, nullable=False)

    camera_id = Column(String, nullable=False)