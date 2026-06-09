"""
Entidade de domínio: Detection

Representa uma detecção de objeto em um frame de câmera.
Agnóstica à infraestrutura — sem SQLAlchemy, sem Pydantic, sem JSON.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone

from domain.enums import DetectionCategory, DetectionSource
from domain.value_objects.bbox import BoundingBox


@dataclass
class Detection:
    """
    Uma detecção de objeto produzida pelo pipeline de inferência.

    Attributes:
        label:        Rótulo bruto do modelo (ex: 'motorcycle', 'no_helmet').
        category:     Categoria semântica de alto nível.
        confidence:   Score de confiança do modelo no intervalo [0.0, 1.0].
        bbox:         Bounding box normalizado.
        camera_id:    Identificador da câmera de origem.
        source_model: Modelo que gerou esta detecção.
        frame_id:     UUID do frame de origem (None se não disponível).
        timestamp:    Momento da detecção (UTC). Preenchido automaticamente.
        is_motorcycle: Flag de conveniência para roteamento no pipeline.
    """

    label: str
    category: DetectionCategory
    confidence: float
    bbox: BoundingBox
    camera_id: str
    source_model: DetectionSource
    frame_id: str | None = None
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )
    is_motorcycle: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"Detection.confidence={self.confidence:.4f} fora de [0, 1]."
            )
        if not self.label:
            raise ValueError("Detection.label não pode ser vazio.")
        if not self.camera_id:
            raise ValueError("Detection.camera_id não pode ser vazio.")

    @classmethod
    def from_dict(cls, data: dict, camera_id: str) -> "Detection":
        """
        Constrói uma Detection a partir do dicionário produzido pelos detectores.

        Exemplo de entrada:
            {
                "label": "motorcycle",
                "category": "motorcycle",
                "confidence": 0.82,
                "bbox": [0.1, 0.2, 0.5, 0.7],
                "is_motorcycle": True,
                "source_model": "coco",
            }
        """
        try:
            category = DetectionCategory(data.get("category", "other"))
        except ValueError:
            category = DetectionCategory.OTHER

        try:
            source = DetectionSource(data.get("source_model", "coco"))
        except ValueError:
            source = DetectionSource.COCO

        return cls(
            label=data["label"],
            category=category,
            confidence=round(float(data["confidence"]), 4),
            bbox=BoundingBox.from_list(data["bbox"]),
            camera_id=camera_id,
            source_model=source,
            frame_id=data.get("frame_id"),
            is_motorcycle=bool(data.get("is_motorcycle", False)),
        )
