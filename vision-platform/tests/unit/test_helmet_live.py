"""Testes da verificação de capacete no Live (infrastructure/detectors/helmet_live.py)."""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from infrastructure.detectors.helmet_live import (  # noqa: E402
    HELMET, NO_HELMET, LiveHelmetChecker, best_helmet_class, rider_crop_box,
)


def output(cls, conf, n=50):
    """Saída [1, 6, n] com uma única caixa confiável da classe cls."""
    out = np.zeros((1, 6, n), np.float32)
    out[0, :4, 7] = [320, 320, 100, 200]
    out[0, 4 + cls, 7] = conf
    return [out]


class FakeHelmetDetector:
    def __init__(self, seq):
        self.seq = list(seq)                 # (classe, conf) por chamada
        self.calls = []

    def predict_with_metadata(self, crop):
        self.calls.append(crop.shape)
        cls, conf = self.seq[min(len(self.calls) - 1, len(self.seq) - 1)]
        return output(cls, conf), {}


def moto(tid=1, bbox=(0.4, 0.5, 0.6, 0.9), label="motorcycle"):
    return {"track_id": tid, "label": label, "bbox": list(bbox)}


FRAME = np.zeros((480, 640, 3), np.uint8)


def checker(seq, **kw):
    kw = {"conf": 0.4, "every_n": 1, "min_votes": 3, "min_box_px": 48, **kw}
    return LiveHelmetChecker(detector=FakeHelmetDetector(seq), **kw)


class TestHelpers:

    def test_recorte_inclui_piloto(self):
        x1, y1, x2, y2 = rider_crop_box([0.4, 0.5, 0.6, 0.9])
        assert y1 == pytest.approx(0.02) and x1 == pytest.approx(0.35) and x2 == pytest.approx(0.65)
        assert rider_crop_box([0.0, 0.1, 0.2, 0.5])[1] == 0.0          # limitado à imagem

    def test_melhor_classe(self):
        assert best_helmet_class(output(1, 0.8), 0.4) == (1, pytest.approx(0.8))
        assert best_helmet_class(output(0, 0.3), 0.4) is None
        assert best_helmet_class([], 0.4) is None


class TestChecker:

    def test_sem_capacete_por_votacao_gera_um_registro(self):
        c = checker([(1, 0.9)] * 10)
        reports = [c.update(FRAME, [moto()], i) for i in range(6)]
        assert [len(r) for r in reports] == [0, 0, 1, 0, 0, 0]      # decide no 3º voto, uma vez só
        assert c.status_of(1) == NO_HELMET
        assert c.counts() == {HELMET: 0, NO_HELMET: 1}

    def test_com_capacete_nao_gera_registro(self):
        c = checker([(0, 0.9)] * 5)
        assert not any(c.update(FRAME, [moto()], i) for i in range(5))
        assert c.counts() == {HELMET: 1, NO_HELMET: 0}

    def test_maioria_decide(self):
        c = checker([(1, 0.9), (0, 0.9), (0, 0.9)])
        for i in range(3):
            c.update(FRAME, [moto()], i)
        assert c.status_of(1) == HELMET

    def test_baixa_confianca_nao_vota(self):
        c = checker([(1, 0.2)] * 5)
        for i in range(5):
            c.update(FRAME, [moto()], i)
        assert c.status_of(1) is None

    def test_respeita_intervalo_entre_frames(self):
        c = checker([(1, 0.9)] * 10, every_n=4)
        for i in range(9):
            c.update(FRAME, [moto()], i)
        assert len(c.detector.calls) == 3                              # frames 0, 4, 8

    def test_ignora_moto_pequena_e_outras_classes(self):
        c = checker([(1, 0.9)] * 5)
        c.update(FRAME, [moto(bbox=(0.4, 0.5, 0.45, 0.55)), moto(2, label="car"), {"label": "motorcycle", "bbox": [0.1, 0.1, 0.5, 0.9]}], 0)
        assert c.detector.calls == []

    def test_motos_independentes(self):
        c = checker([(1, 0.9)] * 20)
        for i in range(3):
            c.update(FRAME, [moto(1), moto(2, bbox=(0.1, 0.4, 0.3, 0.9))], i)
        assert c.counts()[NO_HELMET] == 2

    def test_desenha_sem_erro(self):
        c = checker([(1, 0.9)] * 5)
        for i in range(3):
            c.update(FRAME, [moto()], i)
        img = FRAME.copy()
        c.draw(img, [moto()])
        assert img[:, :, 2].max() == 255                               # caixa vermelha

    def test_sem_modelo_fica_desativado(self, monkeypatch):
        from core.settings import settings
        monkeypatch.setattr(settings, "MODEL_PATH", "/nao/existe/helmet.onnx")
        c = LiveHelmetChecker()
        assert not c.enabled and c.update(FRAME, [moto()], 0) == []
