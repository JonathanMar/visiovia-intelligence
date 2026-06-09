import uuid
from datetime import datetime

from sqlalchemy import Column, String, Float, DateTime, Integer
from sqlalchemy.dialects.sqlite import JSON

from infrastructure.database.database import Base


class DetectionModel(Base):
    """Registro individual de uma detecção de objeto em um frame."""

    __tablename__ = "detections"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)

    # Detecção
    label = Column(String, nullable=False)
    category = Column(String, nullable=True)    # vehicle / person / motorcycle / animal / helmet_violation
    confidence = Column(Float, nullable=False)
    bbox = Column(JSON, nullable=False)         # [x1, y1, x2, y2] normalizado [0-1]

    # Origem
    camera_id = Column(String, nullable=False, index=True)
    source_model = Column(String, nullable=True)  # coco / helmet

    # Frame salvo
    frame_path = Column(String, nullable=True)    # /data/frames/YYYY-MM-DD/{frame_id}.jpg


class FrameSnapshotModel(Base):
    """
    Resumo de contagens por frame processado.

    Registra quantas entidades de cada categoria foram detectadas
    no frame, mais o número de violações de capacete confirmadas
    pelo modelo de helmet.

    Um snapshot é criado pelo primary_worker (via COCO) e pode ser
    atualizado pelo persistence_worker quando o helmet_worker
    confirmar violações no mesmo frame_id.
    """

    __tablename__ = "frame_snapshots"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    frame_id = Column(String, nullable=False, unique=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    camera_id = Column(String, nullable=False, index=True)

    # Contagens por categoria (detectadas pelo modelo COCO)
    persons     = Column(Integer, nullable=False, default=0)
    vehicles    = Column(Integer, nullable=False, default=0)
    motorcycles = Column(Integer, nullable=False, default=0)
    animals     = Column(Integer, nullable=False, default=0)
    others      = Column(Integer, nullable=False, default=0)
    total       = Column(Integer, nullable=False, default=0)

    # Violações confirmadas pelo modelo de capacete (atualizado assincronamente)
    helmet_violations = Column(Integer, nullable=False, default=0)

    # Frame JPEG salvo (preenchido quando há violação de capacete)
    frame_path  = Column(String, nullable=True)

    # Latência da inferência COCO (ms)
    latency_ms  = Column(Float, nullable=True)