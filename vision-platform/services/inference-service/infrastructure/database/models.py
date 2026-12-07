import uuid
from sqlalchemy import Column, String, Float, DateTime, Boolean
from sqlalchemy.dialects.sqlite import JSON
from datetime import datetime

from infrastructure.database.database import Base


class DetectionModel(Base):

    __tablename__ = "detections"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))

    timestamp = Column(DateTime, default=datetime.utcnow, index=True)

    # Detecção
    label = Column(String, nullable=False)
    category = Column(String, nullable=True, index=True)   # vehicle / person / motorcycle / helmet_violation
    confidence = Column(Float, nullable=False)
    bbox = Column(JSON, nullable=False)            # [x1, y1, x2, y2] normalizado [0-1]

    # Origem
    camera_id = Column(String, nullable=False, index=True)
    source_model = Column(String, nullable=True)   # coco / helmet

    # Frame salvo
    frame_path = Column(String, nullable=True)     # /data/frames/YYYY-MM-DD/{frame_id}.jpg

    # Validação Humana / TCC (Feedback do Usuário)
    is_correct = Column(Boolean, nullable=True)     # True = Correto, False = Incorreto, None = Pendente
    # Predição original, gravada na 1ª validação (o feedback pode corrigir label/category/bbox).
    # Necessária para a matriz de confusão (predito × real) do protocolo de avaliação.
    pred_label = Column(String, nullable=True)
    pred_category = Column(String, nullable=True)
    pred_bbox = Column(JSON, nullable=True)

    # ── Radar Virtual (CentroidTracker) ─────────────────────────────────
    track_id  = Column(String, nullable=True, index=True)   # ID do objeto rastreado
    speed_kmh = Column(Float, nullable=True)                # Velocidade estimada em km/h