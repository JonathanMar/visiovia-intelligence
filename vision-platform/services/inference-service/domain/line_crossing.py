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
deslocamento do FUNDO entre frames (fluxo óptico em pontos fora das caixas
detectadas, para que um veículo grande passando não pareça movimento da câmera)
e, se a câmera se moveu, o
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


def image_direction_labels(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[str, str]:
    """
    Nomes de sentido pela direção do movimento NA IMAGEM, independente de como a
    linha foi desenhada: (sentido do lado − para o +, sentido do + para o −).
    O lado "+" fica na direção da normal n = (−(y2−y1), x2−x1).
    """
    nx, ny = -(p2[1] - p1[1]), (p2[0] - p1[0])
    if abs(ny) >= abs(nx):
        return ("descendo", "subindo") if ny > 0 else ("subindo", "descendo")
    return ("para a direita", "para a esquerda") if nx > 0 else ("para a esquerda", "para a direita")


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

    def forget(self, line: str, tid: int) -> None:
        """Libera a trilha para contar de novo nesta linha (cruzamento descartado por quem consome)."""
        self._counted.discard((line, tid))

    def forget_track(self, tid: int) -> None:
        """Apaga todo o estado da trilha (sumiu de vez): memória limitada rodando 24/7."""
        for key in [k for k in self._state if k[1] == tid]:
            del self._state[key]
        self._counted = {k for k in self._counted if k[1] != tid}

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
    Detecta movimento da câmera pelo deslocamento do FUNDO entre frames consecutivos.

    Rastreia pontos de canto (Lucas-Kanade) fora das caixas das detecções e usa a
    mediana do deslocamento: um veículo grande atravessando a cena não é confundido
    com movimento da câmera. Sem pontos de fundo suficientes, recorre à correlação
    de fase da imagem inteira. Considera a câmera parada só depois de settle_frames
    frames seguidos com deslocamento abaixo de max_shift_frac (fração da largura).
    """

    MIN_POINTS = 10

    def __init__(self, max_shift_frac: float = 0.004, settle_frames: int = 5, work_width: int = 320):
        self.max_shift_frac = max_shift_frac
        self.settle_frames = settle_frames
        self.work_width = work_width
        self._prev: Optional[np.ndarray] = None
        self._prev_mask: Optional[np.ndarray] = None
        self._still = 0
        self.frames = 0
        self.unstable_frames = 0
        self.last_shift_frac = 0.0

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape
        return cv2.resize(gray, (self.work_width, max(1, int(h * self.work_width / w))))

    @staticmethod
    def _background_mask(shape: tuple[int, int], boxes: Optional[Iterable]) -> np.ndarray:
        h, w = shape
        mask = np.full((h, w), 255, np.uint8)
        for x1, y1, x2, y2 in boxes or ():
            mask[max(0, int(y1 * h)):int(y2 * h) + 1, max(0, int(x1 * w)):int(x2 * w) + 1] = 0
        return mask

    def _shift_px(self, prev: np.ndarray, prev_mask: np.ndarray, cur: np.ndarray) -> float:
        pts = cv2.goodFeaturesToTrack(prev, 200, 0.01, 6, mask=prev_mask)
        if pts is not None and len(pts) >= self.MIN_POINTS:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None)
            ok = status.ravel() == 1
            if ok.sum() >= self.MIN_POINTS:
                return float(np.median(np.linalg.norm((nxt - pts)[ok].reshape(-1, 2), axis=1)))
        a, b = np.float32(prev), np.float32(cur)
        (dx, dy), _ = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
        return float(np.hypot(dx, dy))

    def is_stable(self, frame: np.ndarray, boxes: Optional[Iterable] = None) -> bool:
        """boxes: caixas [x1, y1, x2, y2] normalizadas das detecções do frame (excluídas da medição)."""
        cur = self._prep(frame)
        mask = self._background_mask(cur.shape, boxes)
        self.frames += 1
        if self._prev is None or self._prev.shape != cur.shape:
            self._prev, self._prev_mask, self._still = cur, mask, 0
            self.unstable_frames += 1
            return False
        # pontos de fundo: fora das caixas do frame anterior E do atual
        shift = self._shift_px(self._prev, cv2.bitwise_and(self._prev_mask, mask), cur)
        self._prev, self._prev_mask = cur, mask
        self.last_shift_frac = shift / self.work_width
        self._still = self._still + 1 if self.last_shift_frac <= self.max_shift_frac else 0
        stable = self._still >= self.settle_frames
        if not stable:
            self.unstable_frames += 1
        return stable

    @property
    def unstable_ratio(self) -> float:
        return self.unstable_frames / self.frames if self.frames else 0.0
