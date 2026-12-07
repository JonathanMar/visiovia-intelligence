"""
helmet_live.py — Verificação de capacete por moto rastreada no modo Live.

O detector COCO encontra a moto (com ID do rastreador); este módulo recorta a moto
estendida para cima (para incluir o piloto) e roda o modelo de capacete
(helmet.onnx, classes BikesHelmets / BikesNoHelmets) com o mesmo pré-processamento
do treino (RGB + letterbox). Cada moto acumula votos a cada N frames; com votos
suficientes recebe um estado ("com_capacete" / "sem_capacete"). Uma moto sem
capacete gera UM registro de infração, para validação humana.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from core.settings import settings

logger = logging.getLogger(__name__)

HELMET = "com_capacete"
NO_HELMET = "sem_capacete"
_CLASS_TO_STATUS = {0: HELMET, 1: NO_HELMET}     # BikesHelmets=0, BikesNoHelmets=1

SEATBELT = "com_cinto"
NO_SEATBELT = "sem_cinto"


def rider_crop_box(bbox: list[float]) -> list[float]:
    """Caixa normalizada da moto estendida para cima (piloto) e para os lados."""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    return [max(0.0, x1 - 0.25 * bw), max(0.0, y1 - 1.2 * bh), min(1.0, x2 + 0.25 * bw), min(1.0, y2 + 0.05 * bh)]


def best_helmet_class(outputs: list, conf: float) -> Optional[tuple[int, float]]:
    """(classe, confiança) da caixa mais confiável na saída [1, 4+2, N]; None se nada passar do limiar."""
    if not outputs or outputs[0] is None:
        return None
    raw = np.asarray(outputs[0])
    if raw.ndim == 3:
        raw = raw[0]
    scores = raw[4:6].T                               # [N, 2]
    if scores.size == 0:
        return None
    flat = int(np.argmax(scores))
    anchor, cls = divmod(flat, scores.shape[1])
    best = float(scores[anchor, cls])
    return (cls, best) if best >= conf else None


@dataclass
class _Track:
    votes: Counter = field(default_factory=Counter)
    last_frame: int = -10**9
    status: Optional[str] = None
    reported: bool = False


class TrackSpecialistChecker:
    """
    Estado por track_id de um modelo especialista de 2 classes (capacete ou cinto):
    recorta o objeto rastreado, roda o modelo a cada N frames, decide por votação e
    devolve UMA vez cada objeto confirmado em infração.
    """

    NAME = "especialista"
    TARGET_LABELS: frozenset = frozenset()
    CLASS_TO_STATUS: dict = {}
    OK, VIOLATION = "ok", "infracao"
    TEXT = {}                                       # status -> texto no frame

    def __init__(self, detector=None, conf: float = 0.4, every_n: int = 4, min_votes: int = 3,
                 min_box_px: int = 48, model_path: Optional[str] = None):
        self.conf, self.every_n, self.min_votes, self.min_box_px = conf, every_n, min_votes, min_box_px
        self.detector = detector if detector is not None else self._load(model_path)
        self.tracks: dict[int, _Track] = {}

    def crop_box(self, bbox: list[float]) -> list[float]:
        return list(bbox)

    def _load(self, model_path: Optional[str]):
        from infrastructure.detectors.onnx_detector import ONNXDetector
        try:
            det = ONNXDetector(model_path=model_path, input_width=640, input_height=640, allow_mock=False)
        except Exception as e:
            logger.warning("[LIVE-%s] Modelo indisponível (%s): %s", self.NAME, model_path, e)
            return None
        if det.session is None:
            logger.warning("[LIVE-%s] Modelo não carregado (%s); desativado.", self.NAME, model_path)
            return None
        logger.info("[LIVE-%s] Modelo carregado: %s", self.NAME, model_path)
        return det

    @property
    def enabled(self) -> bool:
        return self.detector is not None

    def counts(self) -> dict:
        c = Counter(t.status for t in self.tracks.values() if t.status)
        return {self.OK: c.get(self.OK, 0), self.VIOLATION: c.get(self.VIOLATION, 0)}

    def status_of(self, track_id) -> Optional[str]:
        t = self.tracks.get(track_id)
        return t.status if t else None

    def update(self, frame: np.ndarray, detections: list[dict], frame_idx: int) -> list[dict]:
        """Avalia as motos do frame; devolve as detecções que acabaram de ser confirmadas SEM capacete."""
        if not self.enabled:
            return []
        h, w = frame.shape[:2]
        new_violations = []
        for d in detections:
            tid = d.get("track_id")
            if d.get("label") not in self.TARGET_LABELS or tid is None or not d.get("bbox"):
                continue
            st = self.tracks.setdefault(tid, _Track())
            x1, y1, x2, y2 = d["bbox"]
            if (y2 - y1) * h < self.min_box_px or frame_idx - st.last_frame < self.every_n:
                continue
            st.last_frame = frame_idx
            cx1, cy1, cx2, cy2 = self.crop_box(d["bbox"])
            crop = frame[int(cy1 * h):int(cy2 * h), int(cx1 * w):int(cx2 * w)]
            if crop.size == 0:
                continue
            try:
                outputs, _ = self.detector.predict_with_metadata(np.ascontiguousarray(crop))
            except Exception as e:
                logger.warning("[LIVE-%s] Falha na inferência: %s", self.NAME, e)
                continue
            best = best_helmet_class(outputs, self.conf)
            if best is None:
                continue
            st.votes[self.CLASS_TO_STATUS[best[0]]] += 1
            if sum(st.votes.values()) >= self.min_votes:
                st.status = st.votes.most_common(1)[0][0]
                if st.status == self.VIOLATION and not st.reported:
                    st.reported = True
                    new_violations.append(d)
        return new_violations

    def draw(self, img: np.ndarray, detections: list[dict]) -> None:
        """Marca no frame as motos já decididas (vermelho = sem capacete, verde = com capacete)."""
        h, w = img.shape[:2]
        for d in detections:
            status = self.status_of(d.get("track_id"))
            if not status or not d.get("bbox"):
                continue
            x1, y1, x2, y2 = d["bbox"]
            p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
            text = self.TEXT.get(status, status)
            if status == self.VIOLATION:
                color = (0, 0, 255)
                cv2.rectangle(img, p1, p2, color, 3)
            else:
                color = (60, 170, 60)
            ty = min(h - 4, p2[1] + 16)
            cv2.rectangle(img, (p1[0], ty - 14), (p1[0] + 9 * len(text), ty + 3), color, -1)
            cv2.putText(img, text, (p1[0] + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


class LiveHelmetChecker(TrackSpecialistChecker):
    """Capacete nas motos rastreadas (helmet.onnx: BikesHelmets / BikesNoHelmets)."""

    NAME = "HELMET"
    TARGET_LABELS = frozenset({"motorcycle"})
    CLASS_TO_STATUS = _CLASS_TO_STATUS
    OK, VIOLATION = HELMET, NO_HELMET
    TEXT = {HELMET: "com capacete", NO_HELMET: "SEM CAPACETE"}

    def __init__(self, detector=None, conf: Optional[float] = None, every_n: Optional[int] = None,
                 min_votes: Optional[int] = None, min_box_px: Optional[int] = None):
        super().__init__(
            detector,
            conf=settings.LIVE_HELMET_CONF if conf is None else conf,
            every_n=settings.LIVE_HELMET_EVERY_N if every_n is None else every_n,
            min_votes=settings.LIVE_HELMET_MIN_VOTES if min_votes is None else min_votes,
            min_box_px=settings.LIVE_HELMET_MIN_BOX_PX if min_box_px is None else min_box_px,
            model_path=settings.MODEL_PATH,
        )

    def crop_box(self, bbox):
        return rider_crop_box(bbox)


class LiveSeatbeltChecker(TrackSpecialistChecker):
    """Cinto nos carros/caminhões/ônibus rastreados (seatbelt.onnx: 0 = sem cinto, 1 = com cinto)."""

    NAME = "SEATBELT"
    TARGET_LABELS = frozenset({"car", "truck", "bus"})
    CLASS_TO_STATUS = {0: NO_SEATBELT, 1: SEATBELT}
    OK, VIOLATION = SEATBELT, NO_SEATBELT
    TEXT = {SEATBELT: "com cinto", NO_SEATBELT: "SEM CINTO"}

    def __init__(self, detector=None, conf: Optional[float] = None, every_n: Optional[int] = None,
                 min_votes: Optional[int] = None, min_box_px: Optional[int] = None):
        super().__init__(
            detector,
            conf=settings.LIVE_HELMET_CONF if conf is None else conf,
            every_n=settings.LIVE_HELMET_EVERY_N if every_n is None else every_n,
            min_votes=settings.LIVE_HELMET_MIN_VOTES if min_votes is None else min_votes,
            min_box_px=settings.LIVE_SEATBELT_MIN_BOX_PX if min_box_px is None else min_box_px,
            model_path=settings.SEATBELT_MODEL_PATH,
        )

    def crop_box(self, bbox):
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        return [max(0.0, x1 - 0.05 * bw), max(0.0, y1 - 0.05 * bh), min(1.0, x2 + 0.05 * bw), min(1.0, y2 + 0.05 * bh)]
