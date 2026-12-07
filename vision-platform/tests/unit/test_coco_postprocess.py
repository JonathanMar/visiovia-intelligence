"""Pós-processamento vetorizado do COCODetector (classe, limiar por classe, letterbox, NMS)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://x")

from infrastructure.detectors.coco_detector import COCODetector  # noqa: E402


def make_det():
    d = COCODetector.__new__(COCODetector)          # sem carregar o ONNX
    d.width = d.height = 640
    d.conf_threshold = 0.25
    d._scale, d._orig_w, d._orig_h = 0.5, 1280, 720   # 1280x720 → 640x360 no letterbox
    return d


def tensor(rows):
    """rows: [(cx, cy, w, h, {class_id: score})] em pixels do tensor 640."""
    raw = np.zeros((84, max(1, len(rows))), dtype=np.float32)
    for j, (cx, cy, w, h, sc) in enumerate(rows):
        raw[:4, j] = (cx, cy, w, h)
        for cid, v in sc.items():
            raw[4 + cid, j] = v
    return [raw[None]]


def test_classe_limiar_e_coordenadas():
    out = make_det().postprocess(tensor([
        (320, 180, 64, 36, {2: 0.9, 7: 0.3}),   # carro
        (100, 100, 20, 20, {0: 0.35}),          # pessoa abaixo do limiar 0,40
        (500, 100, 40, 40, {4: 0.99}),          # airplane: classe ignorada
    ]))
    assert len(out) == 1
    d = out[0]
    assert (d["label"], d["category"], d["class_id"], d["confidence"]) == ("car", "vehicle", 2, 0.9)
    assert np.allclose(d["bbox"], [288 / 640, 162 / 360, 352 / 640, 198 / 360])
    assert all(isinstance(v, float) for v in d["bbox"]) and isinstance(d["class_id"], int)


def test_nms_mesma_classe_e_caixa_degenerada():
    out = make_det().postprocess(tensor([
        (320, 180, 64, 36, {3: 0.8}),
        (322, 181, 64, 36, {3: 0.6}),           # duplicata suprimida
        (322, 181, 64, 36, {0: 0.7}),           # outra classe: mantida
        (50, 50, 1, 1, {2: 0.9}),               # degenerada (< 0,5% do quadro)
    ]))
    assert sorted((d["label"], d["confidence"]) for d in out) == [("motorcycle", 0.8), ("person", 0.7)]
    assert next(d for d in out if d["label"] == "motorcycle")["is_motorcycle"] is True


def test_sem_deteccoes():
    assert make_det().postprocess(tensor([(1, 1, 1, 1, {2: 0.1})])) == []
