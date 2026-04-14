from sqlalchemy import Column, String, Float, DateTime
from sqlalchemy.dialects.postgresql import UUID, ARRAY
import uuid
from datetime import datetime

from app.infra.database import Base

class DetectionModel(Base):
    __tablename__ = "detections"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    timestamp = Column(DateTime, default=datetime.utcnow)

    label = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    bbox = Column(ARRAY(Float), nullable=False)

    camera_id = Column(String, nullable=True)