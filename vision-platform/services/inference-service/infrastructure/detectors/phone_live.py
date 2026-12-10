"""
phone_live.py — Verificação de celular ao volante por carro rastreado (experimental).

Regras e limitações em domain/phone_rules.py e docs/CELULAR_AO_VOLANTE.md. O detector padrão é
o próprio YOLOv8n COCO (classes ``person`` = 0 e ``cell phone`` = 67) rodando no recorte
ampliado do para-brisa; ``PHONE_MODEL_PATH`` troca por um modelo especialista com as mesmas
duas classes de saída (pessoa, celular), na ordem configurada em ``PHONE_CLASS_IDS``.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import cv2
import numpy as np

from core.settings import settings
from domain.phone_rules import (DRIVER_SEAT, PhoneParams, PhoneTrack, phone_in_driver_hand, view_of,
                                windshield_box)

logger = logging.getLogger(__name__)

CAR_LABELS = frozenset({"car"})          # caminhão/ônibus: cabine alta, para-brisa fora do padrão
Boxes = list[list[float]]


def yolo_person_phone(outputs, person_id: int, phone_id: int, conf: float) -> tuple[Boxes, Boxes]:
    """Caixas [x1,y1,x2,y2] em pixels do tensor de entrada (640) de pessoas e celulares (sem NMS:
    basta saber SE há celular junto do motorista, não contar celulares)."""
    raw = np.asarray(outputs[0])
    if raw.ndim == 3:
        raw = raw[0]
    raw = raw.T                                          # [N, 4 + classes]
    out = []
    for cid in (person_id, phone_id):
        if 4 + cid >= raw.shape[1]:
            out.append([])
            continue
        sc = raw[:, 4 + cid]
        keep = np.nonzero(sc >= conf)[0]
        keep = keep[np.argsort(-sc[keep])][:20]
        cx, cy, w, h = (raw[keep, k] for k in range(4))
        out.append([[float(a - c / 2), float(b - d / 2), float(a + c / 2), float(b + d / 2)]
                    for a, b, c, d in zip(cx, cy, w, h)])
    return out[0], out[1]


class LivePhoneChecker:
    """Estado por carro rastreado; devolve UMA vez cada carro confirmado com celular na mão."""

    def __init__(self, infer: Optional[Callable[[np.ndarray], tuple[Boxes, Boxes]]] = None,
                 params: Optional[PhoneParams] = None, every_n: int = 4, min_box_px: Optional[int] = None,
                 seat: str = DRIVER_SEAT):
        self.p = params or PhoneParams()
        self.every_n, self.seat = every_n, seat
        self.min_box_px = settings.LIVE_PHONE_MIN_BOX_PX if min_box_px is None else min_box_px
        self.infer = infer if infer is not None else self._load()
        self.tracks: dict[int, PhoneTrack] = {}
        self._last: dict[int, int] = {}                  # tid -> último quadro verificado
        self._seen: dict[int, int] = {}                  # tid -> último quadro em que apareceu

    # ── modelo ──────────────────────────────────────────────────────────────
    def _load(self):
        from infrastructure.detectors.ort_providers import create_session
        path = settings.PHONE_MODEL_PATH or settings.COCO_MODEL_PATH
        try:
            sess = create_session(path)
        except Exception as e:
            logger.warning("[LIVE-PHONE] Modelo indisponível (%s): %s", path, e)
            return None
        inp = sess.get_inputs()[0]
        name = inp.name
        size = inp.shape[2] if isinstance(inp.shape[2], int) else 640
        pid, fid = settings.PHONE_CLASS_IDS
        conf = settings.PHONE_CONF

        def infer(crop: np.ndarray) -> tuple[Boxes, Boxes]:
            s = size / max(crop.shape[:2])
            img = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                             interpolation=cv2.INTER_CUBIC)
            pad = np.full((size, size, 3), 114, np.uint8)
            pad[:img.shape[0], :img.shape[1]] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            blob = np.transpose(pad.astype(np.float32) / 255.0, (2, 0, 1))[None]
            persons, phones = yolo_person_phone(sess.run(None, {name: blob}), pid, fid, conf)
            k = 1 / s                                    # volta para pixels do recorte
            return [[v * k for v in b] for b in persons], [[v * k for v in b] for b in phones]

        logger.info("[LIVE-PHONE] Modelo carregado: %s (experimental)", path)
        return infer

    @property
    def enabled(self) -> bool:
        return self.infer is not None

    def counts(self) -> dict:
        return {"com_celular": sum(t.reported for t in self.tracks.values())}

    # ── laço ────────────────────────────────────────────────────────────────
    def update(self, frame: np.ndarray, detections: list[dict], frame_idx: int, t: float,
               camera_stable: bool = True) -> list[dict]:
        if not self.enabled:
            return []
        h, w = frame.shape[:2]
        new = []
        for d in detections:
            tid, bb = d.get("track_id"), d.get("bbox")
            if d.get("label") not in CAR_LABELS or tid is None or not bb:
                continue
            tr = self.tracks.setdefault(tid, PhoneTrack())
            if not camera_stable:                        # câmera mexendo: crescimento da caixa não vale
                tr.history.clear()
                continue
            if bb[1] < 0.01 or bb[3] > 0.99:             # entrando/saindo pela borda: a caixa cresce
                tr.history.clear()                       # mesmo de traseira, então não vale como vista
                continue
            tr.observe_box(t, bb)
            tr.view = view_of(tr.history, self.p)
            if tr.reported or tr.view != "frente" or (bb[3] - bb[1]) * h < self.min_box_px:
                continue
            if frame_idx - self._last.get(tid, -10**9) < self.every_n:
                continue
            self._last[tid] = frame_idx
            ws = windshield_box(bb, self.p)
            x1, y1 = max(0, int(ws[0] * w)), max(0, int(ws[1] * h))
            x2, y2 = min(w, int(ws[2] * w)), min(h, int(ws[3] * h))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            try:
                persons, phones = self.infer(np.ascontiguousarray(crop))
            except Exception as e:
                logger.warning("[LIVE-PHONE] Falha na inferência: %s", e)
                continue
            region = [0.0, 0.0, float(x2 - x1), float(y2 - y1)]
            if tr.vote(phone_in_driver_hand(region, persons, phones, self.p, self.seat), self.p):
                new.append(d)
        for d in detections:
            if d.get("track_id") is not None:
                self._seen[d["track_id"]] = frame_idx
        for k in [k for k, f in self._seen.items() if frame_idx - f > 300]:   # trilhas que sumiram
            self._seen.pop(k, None)
            self.tracks.pop(k, None)
            self._last.pop(k, None)
        return new

    def draw(self, img: np.ndarray, detections: list[dict]) -> None:
        h, w = img.shape[:2]
        for d in detections:
            tr = self.tracks.get(d.get("track_id"))
            if tr is None or not tr.reported or not d.get("bbox"):
                continue
            x1, y1, x2, y2 = d["bbox"]
            p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
            cv2.rectangle(img, p1, p2, (0, 0, 255), 3)
            text = "CELULAR AO VOLANTE"
            ty = max(14, p1[1] - 4)
            cv2.rectangle(img, (p1[0], ty - 14), (p1[0] + 8 * len(text), ty + 3), (0, 0, 255), -1)
            cv2.putText(img, text, (p1[0] + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
