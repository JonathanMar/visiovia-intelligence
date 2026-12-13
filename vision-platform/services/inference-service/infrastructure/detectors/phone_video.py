"""
phone_video.py — Celular ao volante em VÍDEO ENVIADO (experimental).

Diferenças em relação ao ao vivo (phone_live.py), medidas nos 27 vídeos do campus (4K, 60 qps):

* **Resolução**: o celular tem ~40 px no quadro 4K; reduzido para 1920 e depois para a entrada de
  640 do detector, cai para ~16 px e some. Aqui o recorte sai do quadro ORIGINAL, antes de reduzir,
  e só do lado do motorista no para-brisa (metade direita do carro visto de frente).
* **Modelo**: o YOLOv8n COCO (640) não achou o celular em nenhum quadro, nem com o recorte em 4K;
  o YOLO11s COCO a 1280 achou em 11 quadros do único caso real (até 0,55) e, nos outros 26 vídeos,
  só um sinal de 0,12. Sem o modelo (``VIDEO_PHONE_MODEL_PATH``) a verificação fica desligada.
* **Quadros**: o celular aparece bem por menos de 1 s; enquanto há carro grande no quadro, verifica
  a cada ``check_dt`` (30 por segundo), não só nos quadros analisados pelo resto do pipeline.
* **Confirmação por carro**: um quadro forte (``strong``) ou ``min_hits`` acertos acima de ``weak``
  dentro de ``hit_window_s``; cada carro gera no máximo UMA suspeita.
* **Custo limitado**: até ``max_crops`` carros por verificação, ``car_budget_s`` por carro sem
  nenhum sinal e ``max_infer`` inferências por vídeo.

Câmera na mão: a vista de frente não é deduzida pelo crescimento da caixa (o celular também mexe).
A traseira do carro não mostra motorista segurando celular, e as faixas do para-brisa e do painel
limitam onde o celular conta. Toda saída é suspeita para validação humana, não autuação.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from domain.phone_rules import PHONE_VIOLATION

logger = logging.getLogger(__name__)

PhoneInfer = Callable[[np.ndarray], list[tuple[list[float], float]]]   # recorte -> [(caixa px, conf)]


@dataclass
class VideoPhoneParams:
    min_car_w: float = 0.20      # carro precisa ocupar ≥ 20% da largura do quadro (motorista visível)
    min_zone_px: int = 300       # zona do motorista menor que isso: ampliar demais inventa celular
    zone_x0: float = 0.40        # lado do motorista: de 40% da largura do carro até a borda direita
    zone_top: float = -0.03      # faixa do para-brisa, em fração da altura do carro
    zone_bottom: float = 0.60
    dash_band: float = 0.15      # parte de baixo da faixa: suporte no painel não conta
    strong: float = 0.40
    weak: float = 0.25
    min_hits: int = 2            # ... acertos fracos dentro de hit_window_s
    hit_window_s: float = 1.0
    check_dt: float = 1 / 30     # intervalo mínimo entre verificações (em tempo, não em quadros)
    keep_s: float = 0.6          # carro sem ser visto há mais que isso sai da lista
    car_budget_s: float = 3.0    # carro verificado por tanto tempo sem nenhum sinal: desiste dele
    max_crops: int = 3           # por verificação, só os maiores carros
    max_infer: int = 3000        # teto de inferências por vídeo (vídeo longo ou malicioso)


@dataclass
class _Car:
    bbox: list[float]
    seen: float
    first: Optional[float] = None          # primeira verificação
    hit_ts: list = field(default_factory=list)
    reported: bool = False                 # suspeita gravada OU desistência (orçamento)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _match_score(a, b) -> float:
    """> 0 se as caixas podem ser o mesmo carro (quanto maior, melhor). O lado usado na distância é o
    MENOR dos dois carros: com o lado do maior, o carro que se aproxima "casava" com o estacionado
    ao lado (predio_info_01)."""
    iou = _iou(a, b)
    if iou > 0.3:
        return 1.0 + iou
    side = max(min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]), 1e-6)
    dist = float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2))
    return 1.0 - dist / (0.35 * side) if dist < 0.35 * side else 0.0


def driver_zone(car: list[float], p: VideoPhoneParams) -> list[float]:
    """Faixa do para-brisa do lado do motorista (coordenadas normalizadas do quadro)."""
    x1, y1, x2, y2 = car
    w, h = x2 - x1, y2 - y1
    return [max(0.0, x1 + p.zone_x0 * w), max(0.0, y1 + p.zone_top * h),
            min(1.0, x2 + 0.03 * w), min(1.0, y1 + p.zone_bottom * h)]


def _zone_ok(z, W, H, min_px) -> bool:
    return (z[2] - z[0]) * W >= min_px and (z[3] - z[1]) * H >= min_px // 3


def _phone_in_zone(frame, car, z, infer, p: VideoPhoneParams):
    """Celular mais confiante na zona do motorista, fora da faixa do painel: (conf, caixa) ou None.
    No máximo 1 acerto por carro (as caixas do modelo vêm sem NMS)."""
    H, W = frame.shape[:2]
    X1, Y1, X2, Y2 = int(z[0] * W), int(z[1] * H), int(z[2] * W), int(z[3] * H)
    found = infer(np.ascontiguousarray(frame[Y1:Y2, X1:X2]))
    # painel: faixa de baixo da zona SEM o corte da borda do quadro (suporte de celular não conta)
    dash_y = car[1] + (p.zone_bottom - p.dash_band) * (car[3] - car[1])
    ok = []
    for box, conf in found:
        nb = [(X1 + box[0]) / W, (Y1 + box[1]) / H, (X1 + box[2]) / W, (Y1 + box[3]) / H]
        if conf >= p.weak and (nb[1] + nb[3]) / 2 < dash_y:
            ok.append((conf, nb))
    return max(ok, key=lambda x: x[0]) if ok else None


# Foto: um quadro só, sem confirmação no tempo -> só o acerto forte vale, e a zona mínima é menor
# porque a imagem chega reduzida (1920 px no envio, 1600 px na página de teste), não em 4K.
STILL_MIN_ZONE_PX = 160
STILL_MAX_CARS = 3


def check_still(frame: np.ndarray, detections: list[dict], infer: Optional[PhoneInfer],
                params: Optional[VideoPhoneParams] = None, max_cars: int = STILL_MAX_CARS) -> list[dict]:
    """Celular ao volante numa FOTO: os maiores carros, zona do motorista, acerto >= strong."""
    p = params or VideoPhoneParams()
    if infer is None:
        return []
    H, W = frame.shape[:2]
    cars = [d["bbox"] for d in detections if d.get("label") == "car" and len(d.get("bbox") or []) == 4
            and d["bbox"][2] - d["bbox"][0] >= p.min_car_w]
    cars.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    out, checked = [], []
    for car in cars[:max_cars]:
        if any(_iou(car, c) > 0.3 for c in checked):          # caixa duplicada do mesmo carro: já verificado
            continue
        checked.append(car)
        z = driver_zone(car, p)
        if not _zone_ok(z, W, H, STILL_MIN_ZONE_PX):
            continue
        try:
            best = _phone_in_zone(frame, car, z, infer, p)
        except Exception as e:                       # noqa: BLE001 - suspeita é opcional
            logger.warning("[PHONE] Falha na inferência na foto: %s", e)
            return [o["det"] for o in out]
        if best is None or best[0] < p.strong:
            continue
        conf, nb = best
        out.append({"car": car, "det": {
            "label": "phone_in_hand", "category": PHONE_VIOLATION, "confidence": round(conf, 3),
            "bbox": [round(v, 4) for v in z], "phone_bbox": [round(v, 4) for v in nb],
            "source_model": "phone_still"}})
    return [o["det"] for o in out]


class VideoPhoneChecker:
    """Uma instância por vídeo. ``set_cars`` nos quadros analisados; ``check`` em todo quadro."""

    def __init__(self, infer: Optional[PhoneInfer], params: Optional[VideoPhoneParams] = None):
        self.infer, self.p = infer, params or VideoPhoneParams()
        self.cars: list[_Car] = []
        self._last = -1e9
        self.inferences = 0

    @property
    def enabled(self) -> bool:
        return self.infer is not None

    def hot(self, t: float) -> bool:
        return self.enabled and any(t - c.seen <= self.p.keep_s and not c.reported for c in self.cars)

    def set_cars(self, detections: list[dict], t: float) -> None:
        """Atualiza os carros grandes a partir das detecções do quadro analisado (caixas normalizadas)."""
        used: set[int] = set()
        for d in detections:
            b = d.get("bbox") or []
            if d.get("label") != "car" or len(b) != 4 or b[2] - b[0] < self.p.min_car_w:
                continue
            best, k = 0.0, -1
            for j, c in enumerate(self.cars):            # cada carro casa com uma caixa só, a melhor
                sc = _match_score(c.bbox, b) if j not in used else 0.0
                if sc > best:
                    best, k = sc, j
            if k >= 0:
                used.add(k)
                self.cars[k].bbox, self.cars[k].seen = list(b), t
            else:
                self.cars.append(_Car(list(b), t))
                used.add(len(self.cars) - 1)
        self.cars = [c for c in self.cars if t - c.seen <= self.p.keep_s]

    def check(self, frame: np.ndarray, t: float) -> list[dict]:
        """Procura o celular no quadro ORIGINAL; devolve as suspeitas confirmadas agora (uma por carro)."""
        if not self.enabled or t - self._last < self.p.check_dt - 1e-6:
            return []
        self._last = t
        H, W = frame.shape[:2]
        live = [c for c in self.cars if not c.reported and t - c.seen <= self.p.keep_s]
        live.sort(key=lambda c: -(c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]))
        out = []
        for c in live[:self.p.max_crops]:
            if c.reported:                           # marcado nesta mesma verificação (caixa duplicada)
                continue
            if c.first is None:
                c.first = t
            if not c.hit_ts and t - c.first > self.p.car_budget_s:
                c.reported = True                    # verificado por tempo demais sem sinal: desiste
                continue
            if self.inferences >= self.p.max_infer:
                if self.inferences == self.p.max_infer:
                    logger.warning("[VIDEO-PHONE] Teto de %d verificações no vídeo; o resto fica sem.", self.p.max_infer)
                    self.inferences += 1
                return out
            z = driver_zone(c.bbox, self.p)
            if not _zone_ok(z, W, H, self.p.min_zone_px):
                continue
            self.inferences += 1
            try:
                best = _phone_in_zone(frame, c.bbox, z, self.infer, self.p)
            except Exception as e:                   # noqa: BLE001 - suspeita é opcional, vídeo segue
                logger.warning("[VIDEO-PHONE] Falha na inferência: %s", e)
                self.infer = None
                return out
            if best is None:
                continue
            conf, nb = best
            c.hit_ts = [h for h in c.hit_ts if t - h <= self.p.hit_window_s] + [t]
            if conf < self.p.strong and len(c.hit_ts) < self.p.min_hits:
                continue
            c.reported = True
            px, py = (nb[0] + nb[2]) / 2, (nb[1] + nb[3]) / 2
            for o in self.cars:                      # caixa duplicada do MESMO carro: uma suspeita só
                if o is not c and _iou(o.bbox, c.bbox) > 0.3 and o.bbox[0] <= px <= o.bbox[2] and o.bbox[1] <= py <= o.bbox[3]:
                    o.reported = True
            out.append({                             # caixa e confiança DESTE quadro, o que será gravado
                "label": "phone_in_hand", "category": PHONE_VIOLATION, "confidence": round(conf, 3),
                "bbox": [round(v, 4) for v in z],    # lado do motorista: é o que o revisor precisa ver
                "phone_bbox": [round(v, 4) for v in nb],
                "source_model": "phone_video",
            })
        return out


# ── modelo ──────────────────────────────────────────────────────────────────
_infer_cache: dict[str, Optional[PhoneInfer]] = {}
_failed: dict[str, tuple[float, float]] = {}     # caminho -> (data do arquivo, quando falhou)
_load_lock = __import__("threading").Lock()


def yolo_phone_infer(path: str, phone_id: int = 67, conf: float = 0.2) -> Optional[PhoneInfer]:
    """Carrega (uma vez) um YOLO ONNX e devolve a função recorte -> [(caixa em px do recorte, conf)]."""
    if path in _infer_cache:
        return _infer_cache[path]
    with _load_lock:
        if path in _infer_cache:
            return _infer_cache[path]
        return _load_phone(path, phone_id, conf)


def _load_phone(path: str, phone_id: int, conf: float) -> Optional[PhoneInfer]:
    import time
    mtime = os.path.getmtime(path) if path and os.path.isfile(path) else 0.0
    f = _failed.get(path)
    if f and f[0] == mtime and time.monotonic() - f[1] < 60:   # arquivo quebrado: não tenta a cada foto
        return None
    fn: Optional[PhoneInfer] = None
    if path and os.path.isfile(path):
        try:
            from infrastructure.detectors.ort_providers import create_session
            sess = create_session(path)
            inp = sess.get_inputs()[0]
            name, size = inp.name, (inp.shape[2] if isinstance(inp.shape[2], int) else 1280)

            def fn(crop: np.ndarray) -> list[tuple[list[float], float]]:
                s = size / max(crop.shape[:2])
                img = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                                 interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
                pad = np.full((size, size, 3), 114, np.uint8)
                pad[:img.shape[0], :img.shape[1]] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                blob = np.transpose(pad.astype(np.float32) / 255.0, (2, 0, 1))[None]
                raw = np.asarray(sess.run(None, {name: blob})[0])
                raw = (raw[0] if raw.ndim == 3 else raw).T          # [N, 4 + classes]
                if 4 + phone_id >= raw.shape[1]:
                    return []
                sc = raw[:, 4 + phone_id]
                keep = np.nonzero(sc >= conf)[0]
                keep = keep[np.argsort(-sc[keep])][:10]
                return [([float((r[0] - r[2] / 2) / s), float((r[1] - r[3] / 2) / s),
                          float((r[0] + r[2] / 2) / s), float((r[1] + r[3] / 2) / s)], float(sc[k]))
                        for k, r in zip(keep, raw[keep])]

            logger.info("[VIDEO-PHONE] Modelo carregado: %s (entrada %d, experimental)", path, size)
        except Exception as e:                      # noqa: BLE001
            logger.warning("[VIDEO-PHONE] Modelo indisponível (%s): %s", path, e)
            fn = None
    if fn is not None:                              # falha não fica em cache: copiar o modelo depois vale
        _infer_cache[path] = fn
    else:
        _failed[path] = (mtime, time.monotonic())
    return fn
