"""
Value Object: BoundingBox

Representa um retângulo de detecção em coordenadas normalizadas [0, 1].
Imutável e auto-validado na construção.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    """
    Bounding box normalizado no intervalo [0.0, 1.0].

    Coordenadas relativas à dimensão do frame:
        x1, y1 → canto superior esquerdo
        x2, y2 → canto inferior direito

    Raises:
        ValueError: se qualquer coordenada estiver fora de [0, 1]
                    ou se x1 >= x2 ou y1 >= y2.
    """

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name, value in [("x1", self.x1), ("y1", self.y1),
                             ("x2", self.x2), ("y2", self.y2)]:
            if not (0.0 <= value <= 1.0):
                raise ValueError(
                    f"BoundingBox.{name}={value:.4f} fora do intervalo [0, 1]."
                )
        if self.x1 >= self.x2:
            raise ValueError(
                f"BoundingBox inválido: x1={self.x1} >= x2={self.x2}."
            )
        if self.y1 >= self.y2:
            raise ValueError(
                f"BoundingBox inválido: y1={self.y1} >= y2={self.y2}."
            )

    @classmethod
    def from_list(cls, coords: list[float]) -> "BoundingBox":
        """
        Cria um BoundingBox a partir de uma lista [x1, y1, x2, y2].

        Args:
            coords: Lista com exatamente 4 floats.

        Raises:
            ValueError: se a lista não tiver exatamente 4 elementos.
        """
        if len(coords) != 4:
            raise ValueError(
                f"BoundingBox.from_list espera 4 valores, recebeu {len(coords)}."
            )
        return cls(*coords)

    def to_list(self) -> list[float]:
        """Serializa o bbox como lista [x1, y1, x2, y2]."""
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height
