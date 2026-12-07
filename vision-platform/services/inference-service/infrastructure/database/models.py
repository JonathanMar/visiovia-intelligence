import uuid
from sqlalchemy import Column, String, Float, DateTime, Boolean, Integer, ForeignKey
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

    # ── Autoria da validação (login) ────────────────────────────────────
    validated_by = Column(String, nullable=True)     # nome de usuário de quem validou por último
    validated_at = Column(DateTime, nullable=True)


class UserModel(Base):
    """Usuário do painel. Papéis: admin, operador (valida e opera), leitor (só consulta)."""

    __tablename__ = "users"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    username = Column(String, nullable=False, unique=True, index=True)   # minúsculas
    full_name = Column(String, nullable=True)
    password_hash = Column(String, nullable=False)
    role = Column(String, nullable=False, default="leitor")
    is_active = Column(Boolean, nullable=False, default=True)
    must_change_password = Column(Boolean, nullable=False, default=False)
    failed_attempts = Column(Integer, nullable=False, default=0)
    locked_until = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login_at = Column(DateTime, nullable=True)
    password_changed_at = Column(DateTime, nullable=True)


class AuthSessionModel(Base):
    """Sessão de login. Guarda só o SHA-256 do token do cookie."""

    __tablename__ = "auth_sessions"

    token_hash = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime, nullable=False)       # limite absoluto
    last_seen_at = Column(DateTime, default=datetime.utcnow)
    ip = Column(String, nullable=True)
    user_agent = Column(String, nullable=True)


class AuditLogModel(Base):
    """Trilha de auditoria: login, logout, senha, usuários e validações."""

    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    username = Column(String, nullable=True, index=True)
    action = Column(String, nullable=False, index=True)
    detail = Column(JSON, nullable=True)
    ip = Column(String, nullable=True)