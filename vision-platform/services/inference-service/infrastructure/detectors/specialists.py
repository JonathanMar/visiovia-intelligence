"""
specialists.py — Modelos especialistas (capacete e cinto) sobre imagens e recortes.

Os dois modelos são YOLO de 2 classes exportados em ONNX (saída [1, 6, N]) e foram
treinados com pré-processamento Ultralytics (RGB + letterbox 640). Aqui eles rodam:
  - na imagem inteira (fotos aproximadas, como as dos datasets), e
  - em recortes das motos / veículos encontrados pelo COCO (cenas de rua),
com as caixas devolvidas em coordenadas normalizadas da imagem original e NMS entre
as duas classes (a mesma pessoa não pode estar "com" e "sem" ao mesmo tempo).

Sem o arquivo do modelo o especialista fica desativado (enabled=False); nunca há
detecções simuladas.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Iterable, Optional

import numpy as np

from core.settings import settings
from infrastructure.detectors.coco_detector import _iou
from infrastructure.detectors.onnx_detector import ONNXDetector
from workers.seatbelt_worker import postprocess_seatbelt  # decodificação genérica [1, 6, N] + letterbox

logger = logging.getLogger(__name__)

# class_id -> (label, categoria)
HELMET_CLASSES = {0: ("BikesHelmets", "motorcycle"), 1: ("BikesNoHelmets", "helmet_violation")}
SEATBELT_CLASSES = {0: ("person_without_seatbelt", "seatbelt_violation"), 1: ("person_with_seatbelt", "seatbelt_ok")}

VEHICLE_LABELS = {"car", "truck", "bus"}


def agnostic_nms(dets: list[dict], iou: float = 0.5) -> list[dict]:
    """NMS sem distinção de classe (mantém a caixa mais confiável)."""
    kept: list[dict] = []
    for d in sorted(dets, key=lambda x: x["confidence"], reverse=True):
        if all(_iou(d["bbox"], k["bbox"]) <= iou for k in kept):
            kept.append(d)
    return kept


def expand_box(bbox, left=0.0, top=0.0, right=0.0, bottom=0.0) -> list[float]:
    """Expande uma caixa normalizada por frações da largura/altura, limitada a [0, 1]."""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    return [max(0.0, x1 - left * bw), max(0.0, y1 - top * bh), min(1.0, x2 + right * bw), min(1.0, y2 + bottom * bh)]


def rider_box(bbox) -> list[float]:
    """Moto + piloto: estende para cima e para os lados."""
    return expand_box(bbox, 0.25, 1.2, 0.25, 0.05)


def vehicle_box(bbox) -> list[float]:
    return expand_box(bbox, 0.05, 0.05, 0.05, 0.05)


class SpecialistModel:
    """Um modelo YOLO de 2 classes em ONNX, aplicado à imagem e a recortes dela."""

    def __init__(self, name: str, model_path: str, classes: dict, conf: float, detector=None):
        self.name = name
        self.model_path = model_path
        self.classes = classes
        self.conf = conf
        if detector is None:
            try:
                detector = ONNXDetector(model_path=model_path, input_width=640, input_height=640, allow_mock=False)
            except Exception as e:
                logger.warning("[%s] modelo indisponível (%s): %s", name, model_path, e)
                detector = None
            if detector is not None and detector.session is None:
                logger.warning("[%s] modelo não carregado: %s", name, model_path)
                detector = None
        self.detector = detector

    @property
    def enabled(self) -> bool:
        return self.detector is not None

    def detect_region(self, frame: np.ndarray, region: Optional[list[float]] = None) -> list[dict]:
        """Roda o modelo na imagem (region=None) ou num recorte normalizado; caixas na imagem inteira."""
        if not self.enabled:
            return []
        H, W = frame.shape[:2]
        if region is None:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0, y0 = int(region[0] * W), int(region[1] * H)
            x1, y1 = int(round(region[2] * W)), int(round(region[3] * H))
        crop = frame[y0:y1, x0:x1]
        if crop.shape[0] < 16 or crop.shape[1] < 16:
            return []
        outputs, meta = self.detector.predict_with_metadata(np.ascontiguousarray(crop))
        dets = postprocess_seatbelt(outputs, self.conf, 640, 640, meta)
        cw, ch = x1 - x0, y1 - y0
        out = []
        for d in dets:
            bx1, by1, bx2, by2 = d["bbox"]
            label, category = self.classes[d["class_id"]]
            out.append({
                "class_id": d["class_id"],
                "label": label,
                "category": category,
                "confidence": d["confidence"],
                "bbox": [(x0 + bx1 * cw) / W, (y0 + by1 * ch) / H, (x0 + bx2 * cw) / W, (y0 + by2 * ch) / H],
                "source_model": self.name,
            })
        return out

    def detect(self, frame: np.ndarray, regions: Iterable[list[float]] = (), full_frame: bool = True) -> list[dict]:
        dets = self.detect_region(frame) if full_frame else []
        for r in regions:
            dets += self.detect_region(frame, r)
        return agnostic_nms(dets)


@lru_cache(maxsize=1)
def helmet_model() -> SpecialistModel:
    return SpecialistModel("helmet", settings.MODEL_PATH, HELMET_CLASSES, settings.SPECIALIST_CONF)


@lru_cache(maxsize=1)
def seatbelt_model() -> SpecialistModel:
    return SpecialistModel("seatbelt", settings.SEATBELT_MODEL_PATH, SEATBELT_CLASSES, settings.SPECIALIST_CONF)


def analyze_image(frame: np.ndarray, coco_dets: list[dict], helmet: Optional[SpecialistModel] = None,
                  seatbelt: Optional[SpecialistModel] = None) -> tuple[list[dict], dict]:
    """
    Capacete e cinto numa imagem: imagem inteira + recortes das motos (capacete) e dos
    veículos (cinto) detectados pelo COCO. Devolve (detecções, {"helmet": bool, "seatbelt": bool}).
    """
    helmet = helmet or helmet_model()
    seatbelt = seatbelt or seatbelt_model()
    H, W = frame.shape[:2]

    def big(b, min_px):
        return (b[2] - b[0]) * W >= min_px and (b[3] - b[1]) * H >= min_px

    motos = [rider_box(d["bbox"]) for d in coco_dets if d.get("label") == "motorcycle" and big(d["bbox"], 24)]
    vehicles = [vehicle_box(d["bbox"]) for d in coco_dets if d.get("label") in VEHICLE_LABELS and big(d["bbox"], 64)]
    dets = helmet.detect(frame, motos) + seatbelt.detect(frame, vehicles)
    return dets, {"helmet": helmet.enabled, "seatbelt": seatbelt.enabled}
