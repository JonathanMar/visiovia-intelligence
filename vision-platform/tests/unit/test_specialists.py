"""Testes de infrastructure/detectors/specialists.py (capacete e cinto em imagens)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from infrastructure.detectors.specialists import (  # noqa: E402
    HELMET_CLASSES, SEATBELT_CLASSES, SpecialistModel, agnostic_nms, analyze_image, rider_box,
)


class FakeONNX:
    """Devolve uma caixa no centro do recorte (em pixels do tensor 640) com a classe pedida."""

    def __init__(self, cls, conf=0.9, extra=None):
        self.cls, self.conf, self.extra, self.crops = cls, conf, extra, []

    def predict_with_metadata(self, crop):
        self.crops.append(crop.shape[:2])
        h, w = crop.shape[:2]
        out = np.zeros((1, 6, 20), np.float32)
        out[0, :4, 0] = [320, 320, 128, 128]
        out[0, 4 + self.cls, 0] = self.conf
        if self.extra:                                   # 2ª caixa sobreposta da outra classe
            out[0, :4, 1] = [322, 322, 128, 128]
            out[0, 4 + (1 - self.cls), 1] = self.extra
        meta = {"pad_x": 0, "pad_y": 0, "scale_x": 640 / w, "scale_y": 640 / h, "orig_w": w, "orig_h": h}
        return [out], meta


FRAME = np.zeros((400, 800, 3), np.uint8)


def model(name, classes, fake):
    return SpecialistModel(name, "/fake", classes, 0.4, detector=fake)


class TestSpecialistModel:

    def test_caixa_volta_para_a_imagem_inteira(self):
        m = model("helmet", HELMET_CLASSES, FakeONNX(1))
        (d,) = m.detect_region(FRAME, [0.5, 0.5, 1.0, 1.0])               # recorte = quadrante inferior direito
        x1, y1, x2, y2 = d["bbox"]
        assert 0.5 < x1 < x2 < 1.0 and 0.5 < y1 < y2 < 1.0
        assert (x1 + x2) / 2 == pytest.approx(0.75, abs=0.01)
        assert d["label"] == "BikesNoHelmets" and d["category"] == "helmet_violation"

    def test_cinto_classes(self):
        assert model("seatbelt", SEATBELT_CLASSES, FakeONNX(0)).detect_region(FRAME)[0]["category"] == "seatbelt_violation"
        assert model("seatbelt", SEATBELT_CLASSES, FakeONNX(1)).detect_region(FRAME)[0]["category"] == "seatbelt_ok"

    def test_nms_entre_classes_mantem_a_mais_confiavel(self):
        dets = model("seatbelt", SEATBELT_CLASSES, FakeONNX(0, 0.9, extra=0.6)).detect(FRAME)
        assert [d["label"] for d in dets] == ["person_without_seatbelt"]

    def test_sem_modelo_nao_inventa_deteccoes(self):
        m = SpecialistModel("helmet", "/nao/existe.onnx", HELMET_CLASSES, 0.4)
        assert not m.enabled and m.detect(FRAME, [[0, 0, 1, 1]]) == []

    def test_nms_agnostico(self):
        a = {"bbox": [0, 0, .5, .5], "confidence": .9}
        b = {"bbox": [0, 0, .5, .5], "confidence": .5}
        c = {"bbox": [.6, .6, .9, .9], "confidence": .4}
        assert agnostic_nms([b, a, c]) == [a, c]


class TestAnalyzeImage:

    def test_recortes_de_motos_e_veiculos(self):
        hf, sf = FakeONNX(1), FakeONNX(0)
        coco = [{"label": "motorcycle", "bbox": [0.1, 0.5, 0.2, 0.9]},
                {"label": "car", "bbox": [0.5, 0.3, 0.9, 0.9]},
                {"label": "person", "bbox": [0.3, 0.3, 0.4, 0.9]},
                {"label": "car", "bbox": [0.0, 0.0, 0.02, 0.02]}]               # pequeno demais: ignorado
        dets, models = analyze_image(FRAME, coco, model("helmet", HELMET_CLASSES, hf),
                                     model("seatbelt", SEATBELT_CLASSES, sf))
        assert models == {"helmet": True, "seatbelt": True}
        assert len(hf.crops) == 2 and len(sf.crops) == 2                     # imagem inteira + 1 recorte cada
        assert {d["category"] for d in dets} == {"helmet_violation", "seatbelt_violation"}
        assert {d["source_model"] for d in dets} == {"helmet", "seatbelt"}

    def test_recorte_do_piloto(self):
        assert rider_box([0.4, 0.5, 0.6, 0.9])[1] == pytest.approx(0.02)
