"""
Enumerações do domínio de detecção de tráfego.

Estas enums são agnósticas à infraestrutura — não dependem de SQLAlchemy,
Pydantic ou qualquer framework externo.
"""

from enum import Enum


class DetectionCategory(str, Enum):
    """Categoria semântica de alto nível de uma detecção."""
    VEHICLE           = "vehicle"
    PERSON            = "person"
    MOTORCYCLE        = "motorcycle"
    HELMET_VIOLATION  = "helmet_violation"
    OTHER             = "other"


class DetectionSource(str, Enum):
    """Modelo ONNX que gerou a detecção."""
    COCO   = "coco"
    HELMET = "helmet"
