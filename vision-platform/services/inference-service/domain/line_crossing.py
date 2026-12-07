"""
line_crossing.py — Eventos de circulação em linhas virtuais.

Recebe as detecções JÁ rastreadas (saída do CentroidTracker: dicts com "track_id",
"label" e "bbox" normalizado [x1, y1, x2, y2]) e gera um evento quando o centróide de
um objeto atravessa uma linha virtual configurada em coordenadas de pixel da imagem.

Os eventos descrevem CIRCULAÇÃO (classe, ID, sentido, instante). Eles não indicam
infração, ultrapassagem ou qualquer irregularidade.

Sentido do cruzamento
---------------------
Para a linha P1→P2, o lado de um ponto C é o sinal do produto vetorial
(P2 − P1) × (C − P1). Em coordenadas de imagem (y para baixo):
  - linha horizontal da esquerda para a direita: lado "+" = abaixo da linha;
  - cruzar do lado "−" para o "+" gera o rótulo direction_labels[0],
    do "+" para o "−" gera direction_labels[1].

Anti-duplicidade
----------------
  - Histerese: o lado só é confirmado quando o centróide está a mais de margin_px
    da linha, então tremulação em cima da linha não gera eventos.
  - Cada (linha, track_id) gera no máximo um evento.

Câmera em movimento (smartphone)
--------------------------------
Linha estática só faz sentido com câmera parada. CameraMotionGuard estima o
deslocamento global entre frames (correlação de fase) e, se a câmera se moveu, o
detector descarta as posições de referência e não registra eventos até a imagem
estabilizar. Não há compensação de movimento: frames instáveis ficam simplesmente
sem eventos, e o relatório mostra a fração de frames afetada.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class VirtualLine:
    """Linha virtual em pixels da imagem (mesma resolução dos frames processados)."""
    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    direction_labels: tuple[str, str] = ("sentido_1", "sentido_2")
    margin_px: float = 6.0

    def __post_init__(self):
        if np.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]) < 1.0:
            raise ValueError(f"linha '{self.name}' degenerada: P1 e P2 coincidem")

    @classmethod
    def from_normalized(cls, name: str, coords: Iterable[float], width: int, height: int, **kw) -> "VirtualLine":
        x1, y1, x2, y2 = coords
        return cls(name, (x1 * width, y1 * height), (x2 * width, y2 * height), **kw)

    def signed_distance(self, pt: tuple[float, float]) -> float:
        """Distância com sinal (px) do ponto à reta suporte; o sinal indica o lado."""
        (x1, y1), (x2, y2) = self.p1, self.p2
        cross = (x2 - x1) * (pt[1] - y1) - (y2 - y1) * (pt[0] - x1)
        return cross / np.hypot(x2 - x1, y2 - y1)

    def crosses_segment(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        """True se o trajeto a→b cruza o SEGMENTO P1–P2 (não só a reta infinita)."""
        da, db = self.signed_distance(a), self.signed_distance(b)
        if da == db or (da > 0) == (db > 0):
            return False
        t = da / (da - db)
        ix, iy = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        (x1, y1), (x2, y2) = self.p1, self.p2
        seg2 = (x2 - x1) ** 2 + (y2 - y1) ** 2
        u = ((ix - x1) * (x2 - x1) + (iy - y1) * (y2 - y1)) / seg2
        return 0.0 <= u <= 1.0


@dataclass
class CrossingEvent:
    line: str
    track_id: int
    label: str
    direction: str
    frame: int
    timestamp_s: float

    def as_dict(self) -> dict:
        return {"linha": self.line, "track_id": self.track_id, "classe": self.label,
                "sentido": self.direction, "frame": self.frame, "tempo_s": round(self.timestamp_s, 3)}


@dataclass
class _TrackState:
    side: int = 0                                  # −1, +1 ou 0 (ainda indefinido)
    anchor: Optional[tuple[float, float]] = None   # último ponto com lado confirmado
    labels: dict = field(default_factory=dict)     # votos de classe


class LineCrossingDetector:
    """Gera CrossingEvent a partir das detecções rastreadas de cada frame."""

    def __init__(self, lines: Iterable[VirtualLine], classes: Optional[Iterable[str]] = None):
        self.lines = list(lines)
        if len({ln.name for ln in self.lines}) != len(self.lines):
            raise ValueError("nomes de linha repetidos")
        self.classes = set(classes) if classes is not None else None
        self._state: dict[tuple[str, int], _TrackState] = {}
        self._counted: set[tuple[str, int]] = set()
        self.events: list[CrossingEvent] = []

    def reset_positions(self) -> None:
        """Esquece as posições de referência (usar quando a câmera se mover)."""
        for st in self._state.values():
            st.side, st.anchor = 0, None

    def update(self, detections: list[dict], frame_w: int, frame_h: int,
               frame_idx: int, timestamp_s: float) -> list[CrossingEvent]:
        new_events = []
        for det in detections:
            tid = det.get("track_id")
            label = det.get("label")
            if tid is None or (self.classes is not None and label not in self.classes):
                continue
            x1, y1, x2, y2 = det["bbox"]
            pt = ((x1 + x2) / 2 * frame_w, (y1 + y2) / 2 * frame_h)
            for ln in self.lines:
                key = (ln.name, tid)
                st = self._state.setdefault(key, _TrackState())
                st.labels[label] = st.labels.get(label, 0) + 1
                d = ln.signed_distance(pt)
                if abs(d) <= ln.margin_px:
                    continue                       # zona de histerese: não confirma lado
                side = 1 if d > 0 else -1
                if st.side == 0:
                    st.side, st.anchor = side, pt
                    continue
                if side != st.side:
                    crossed = ln.crosses_segment(st.anchor, pt)
                    if crossed and key not in self._counted:
                        self._counted.add(key)
                        direction = ln.direction_labels[0] if st.side < 0 else ln.direction_labels[1]
                        best_label = max(st.labels, key=st.labels.get)
                        ev = CrossingEvent(ln.name, tid, best_label, direction, frame_idx, timestamp_s)
                        self.events.append(ev)
                        new_events.append(ev)
                st.side, st.anchor = side, pt
        return new_events

    def summary(self) -> dict:
        out: dict = {}
        for ev in self.events:
            out.setdefault(ev.line, {}).setdefault(ev.direction, {}).setdefault(ev.label, 0)
            out[ev.line][ev.direction][ev.label] += 1
        return out


class CameraMotionGuard:
    """
    Detecta movimento da câmera pelo deslocamento global entre frames consecutivos
    (cv2.phaseCorrelate em imagem reduzida). Considera a câmera parada só depois de
    settle_frames frames seguidos com deslocamento abaixo de max_shift_frac.
    """

    def __init__(self, max_shift_frac: float = 0.004, settle_frames: int = 5, work_width: int = 320):
        self.max_shift_frac = max_shift_frac
        self.settle_frames = settle_frames
        self.work_width = work_width
        self._prev: Optional[np.ndarray] = None
        self._still = 0
        self.frames = 0
        self.unstable_frames = 0
        self.last_shift_frac = 0.0

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape
        small = cv2.resize(gray, (self.work_width, max(1, int(h * self.work_width / w))))
        return np.float32(small)

    def is_stable(self, frame: np.ndarray) -> bool:
        cur = self._prep(frame)
        self.frames += 1
        if self._prev is None or self._prev.shape != cur.shape:
            self._prev, self._still = cur, 0
            self.unstable_frames += 1
            return False
        win = cv2.createHanningWindow(cur.shape[::-1], cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(self._prev, cur, win)
        self._prev = cur
        self.last_shift_frac = float(np.hypot(dx, dy)) / self.work_width
        self._still = self._still + 1 if self.last_shift_frac <= self.max_shift_frac else 0
        stable = self._still >= self.settle_frames
        if not stable:
            self.unstable_frames += 1
        return stable

    @property
    def unstable_ratio(self) -> float:
        return self.unstable_frames / self.frames if self.frames else 0.0
