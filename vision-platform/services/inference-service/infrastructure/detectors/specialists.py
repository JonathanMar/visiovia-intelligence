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


SMALL_MOTO_PX = 96   # moto mais baixa que isso (pixels): o recorte justo fica pequeno demais para o capacete
SMALL_MOTO_CONF = 0.45   # no recorte largo, pedestre atrás de moto estacionada saía com 0,43–0,44
MAX_WIDE_CROPS = 6       # teto por imagem: uma foto com dezenas de motos pequenas não multiplica as inferências


def context_box(bbox) -> list[float]:
    """Moto pequena (longe da câmera): recorte largo em volta, parecido com as cenas do treino.
    No recorte justo de ~40 px o modelo não acha nada; com o contexto, o garupa sem capacete
    do vídeo auditorio_10 aparece com confiança 0,47–0,66 (medido)."""
    return expand_box(bbox, 4.0, 4.6, 4.0, 2.0)


SEATBELT_MAX_Y = 0.6   # "sem cinto" dentro de um carro só vale na parte de cima (para-brisa/janela).
# Medido nos vídeos do campus: os falsos ficavam em rodas e farol (80–92% da altura do carro) e o
# motorista entre 20 e 35%; nas 154 imagens validadas como corretas, nenhuma passava de 60%.


SEATBELT_MAX_Y_BUS = 0.7   # ônibus de frente: a caixa cobre o tronco do motorista, mais baixa na cabine


def _low_in_vehicle(d: dict, raw_vehicles: list[tuple[list[float], str]]) -> bool:
    """True se o centro da caixa cai na parte de baixo de TODOS os veículos que a contêm.
    Basta estar na parte de cima de um deles: numa fila vista de frente, o motorista do carro da
    frente fica na base do carro de trás (caixas sobrepostas)."""
    x1, y1, x2, y2 = d["bbox"]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    inside = [(v, lab) for v, lab in raw_vehicles if v[0] <= cx <= v[2] and v[1] <= cy <= v[3] and v[3] > v[1]]
    if not inside:
        return False
    return all((cy - v[1]) / (v[3] - v[1]) > (SEATBELT_MAX_Y_BUS if lab == "bus" else SEATBELT_MAX_Y)
               for v, lab in inside)


def vehicle_box(bbox) -> list[float]:
    return expand_box(bbox, 0.05, 0.05, 0.05, 0.05)


class SpecialistModel:
    """Um modelo YOLO de 2 classes em ONNX, aplicado à imagem e a recortes dela."""

    def __init__(self, name: str, model_path: str, classes: dict, conf: float, detector=None,
                 input_size: int = 640, source: Optional[str] = None):
        self.name = name
        self.source = source or name          # vai para source_model no banco
        self.model_path = model_path
        self.classes = classes
        self.conf = conf
        self.input_size = input_size
        if detector is None:
            try:
                detector = ONNXDetector(model_path=model_path, input_width=input_size, input_height=input_size,
                                        allow_mock=False)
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
        dets = postprocess_seatbelt(outputs, self.conf, self.input_size, self.input_size, meta,
                                    class_names={k: v[0] for k, v in self.classes.items()})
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
                "source_model": self.source,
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


def _center_in(d: dict, regions: list[list[float]]) -> bool:
    x1, y1, x2, y2 = d["bbox"]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regions)


def analyze_image(frame: np.ndarray, coco_dets: list[dict], helmet: Optional[SpecialistModel] = None,
                  seatbelt: Optional[SpecialistModel] = None,
                  single_model_without_vehicle: bool = True, plugins: Optional[list] = None,
                  video: bool = False) -> tuple[list[dict], dict]:
    """
    Capacete e cinto numa imagem, coerentes com o veículo (como no vídeo ao vivo):

    - Os dois especialistas rodam na imagem inteira e nos recortes (motos para o capacete,
      carros/caminhões/ônibus para o cinto): nas fotos aproximadas o COCO muitas vezes não acha
      a moto, e exigir a moto derrubava a revocação do capacete de 0,96 para 0,65 (medido).
    - Filtro pelo veículo: capacete cujo centro cai dentro de um carro/caminhão/ônibus (e fora da
      região de qualquer moto) é descartado; cinto cujo centro cai na região de uma moto (e fora
      de qualquer carro) também. Assim uma moto nunca recebe "cinto" e um carro nunca "capacete".
    - Sem nenhuma moto/carro do COCO, de qualquer tamanho (foto aproximada), e com os dois modelos
      respondendo, fica só o mais confiante: a foto é de moto ou de carro.
    - Medido nos testes dos datasets: precisão/revocação de cada modelo iguais às de antes
      (capacete 0,90/0,96 em 63 imagens; cinto 0,79/0,87 em 150); modelo errado disparando:
      cinto em fotos de moto 3 → 2, capacete em fotos de carro 14 → 5. Exigir a moto (ou o carro)
      para aceitar o especialista foi testado e descartado: a revocação do capacete caía para 0,65–0,70.

    - Depois rodam os modelos extras de models_local/plugins.json (plugins.py), cada um nas
      regiões que o JSON pede; ``video=True`` pula os extras marcados com "video": false.

    Devolve (detecções, {"helmet": bool, "seatbelt": bool, <extra>: bool, ...}).
    """
    dets, models = _analyze_builtin(frame, coco_dets, helmet, seatbelt, single_model_without_vehicle)
    from infrastructure.detectors.plugins import run_plugins   # import tardio: plugins importa este módulo
    extra, extra_models = run_plugins(frame, coco_dets, plugins, video=video)
    return dets + extra, {**models, **extra_models}


def _analyze_builtin(frame: np.ndarray, coco_dets: list[dict], helmet: Optional[SpecialistModel],
                     seatbelt: Optional[SpecialistModel], single_model_without_vehicle: bool) -> tuple[list[dict], dict]:
    """Capacete e cinto (a lógica descrita em analyze_image)."""
    helmet = helmet or helmet_model()
    seatbelt = seatbelt or seatbelt_model()
    H, W = frame.shape[:2]

    def big(b, min_px):
        return (b[2] - b[0]) * W >= min_px and (b[3] - b[1]) * H >= min_px

    moto_boxes = [d["bbox"] for d in coco_dets if d.get("label") == "motorcycle" and big(d["bbox"], 24)]
    motos = [rider_box(b) for b in moto_boxes]
    vehicles = [vehicle_box(d["bbox"]) for d in coco_dets if d.get("label") in VEHICLE_LABELS and big(d["bbox"], 64)]
    models = {"helmet": helmet.enabled, "seatbelt": seatbelt.enabled}

    h_dets = helmet.detect(frame, motos)
    small = sorted((d for d in coco_dets if d.get("label") == "motorcycle" and big(d["bbox"], 24)
                    and (d["bbox"][3] - d["bbox"][1]) * H < SMALL_MOTO_PX),
                   key=lambda d: -(d.get("confidence") or 0))[:MAX_WIDE_CROPS]
    for b in (d["bbox"] for d in small):   # moto pequena: só vale o que cair em cima dela (o recorte largo pega a rua toda)
        near = [[b[0], rider_box(b)[1], b[2], b[3]]]    # em cima da moto: entre as rodas, na altura do piloto
        extra = [d for d in helmet.detect_region(frame, context_box(b))
                 if d["confidence"] >= SMALL_MOTO_CONF and _center_in(d, near)]
        # só preenche lacuna: não troca a classe de uma cabeça que o recorte justo já viu
        h_dets += [d for d in agnostic_nms(extra) if all(_iou(d["bbox"], o["bbox"]) < 0.3 for o in h_dets)]
    h_dets = [d for d in h_dets if not (_center_in(d, vehicles) and not _center_in(d, motos))]
    raw_vehicles = [(d["bbox"], d["label"]) for d in coco_dets if d.get("label") in VEHICLE_LABELS and big(d["bbox"], 64)]
    s_dets = [d for d in seatbelt.detect(frame, vehicles) if not (_center_in(d, motos) and not _center_in(d, vehicles))
              and not _low_in_vehicle(d, raw_vehicles)]       # roda, farol, para-choque não têm cinto
    any_vehicle = any(d.get("label") in VEHICLE_LABELS | {"motorcycle"} for d in coco_dets)   # de qualquer tamanho
    if single_model_without_vehicle and not any_vehicle and h_dets and s_dets:
        best = lambda ds: max(d["confidence"] for d in ds)   # noqa: E731
        return (h_dets if best(h_dets) >= best(s_dets) else s_dets), models
    return h_dets + s_dets, models
