"""Testes de infrastructure/detectors/specialists.py (capacete e cinto em imagens)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from infrastructure.detectors.specialists import (  # noqa: E402
    HELMET_CLASSES, SEATBELT_CLASSES, SpecialistModel, agnostic_nms, analyze_image, context_box, rider_box,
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


class ByCallONNX:
    """Resposta por chamada: {índice: (classe, conf, [cx, cy] na imagem inteira)}. Chamadas: imagem
    inteira, recortes justos das motos e, por último, o recorte largo de cada moto pequena."""

    def __init__(self, answers, regions):
        self.answers, self.regions, self.n = answers, regions, 0

    def predict_with_metadata(self, crop):
        h, w = crop.shape[:2]
        out = np.zeros((1, 6, 20), np.float32)
        if self.n in self.answers:
            cls, conf, (gx, gy) = self.answers[self.n]
            r = self.regions[self.n]                     # região (normalizada) do recorte desta chamada
            cx = (gx - r[0]) / (r[2] - r[0]) * 640; cy = (gy - r[1]) / (r[3] - r[1]) * 640
            bw = 0.02 / (r[2] - r[0]) * 640; bh = 0.04 / (r[3] - r[1]) * 640   # mesma cabeça nos dois recortes
            out[0, :4, 0] = [cx, cy, bw, bh]
            out[0, 4 + cls, 0] = conf
        self.n += 1
        meta = {"pad_x": 0, "pad_y": 0, "scale_x": 640 / w, "scale_y": 640 / h, "orig_w": w, "orig_h": h}
        return [out], meta


class TestMotoPequena:
    """Moto longe da câmera (< 96 px): o recorte justo é pequeno demais; o largo acha o garupa."""

    MOTO = [0.45, 0.5, 0.5, 0.7]                          # 40 x 80 px no quadro de 800 x 400

    def run(self, answers, moto=None):
        moto = moto or self.MOTO
        regions = [[0, 0, 1, 1], rider_box(moto), context_box(moto)]
        hf = ByCallONNX(answers, regions)
        dets, _ = analyze_image(FRAME, [{"label": "motorcycle", "bbox": moto}],
                                model("helmet", HELMET_CLASSES, hf), model("seatbelt", SEATBELT_CLASSES, FakeONNX(0, 0.0)))
        return [d for d in dets if d["source_model"] == "helmet"], hf.n

    def test_recorte_largo_acha_garupa_sem_capacete(self):
        dets, calls = self.run({2: (1, 0.6, [0.475, 0.5])})
        assert calls == 3 and [d["label"] for d in dets] == ["BikesNoHelmets"]

    def test_moto_grande_nao_usa_recorte_largo(self):
        _, calls = self.run({}, moto=[0.3, 0.3, 0.5, 0.9])          # 240 px de altura
        assert calls == 2

    def test_pedestre_fora_da_moto_nao_conta(self):
        dets, _ = self.run({2: (1, 0.9, [0.56, 0.5])})              # ao lado, não em cima da moto
        assert dets == []

    def test_confianca_baixa_no_recorte_largo_nao_conta(self):
        dets, _ = self.run({2: (1, 0.44, [0.475, 0.5])})
        assert dets == []

    def test_nao_troca_o_que_o_recorte_justo_ja_viu(self):
        dets, _ = self.run({1: (1, 0.5, [0.475, 0.5]), 2: (0, 0.9, [0.475, 0.5])})
        assert [(d["label"], d["confidence"]) for d in dets] == [("BikesNoHelmets", pytest.approx(0.5))]

    def test_teto_de_recortes_largos_por_imagem(self):
        # foto com 10 motos pequenas: imagem inteira + 10 recortes justos + no máximo MAX_WIDE_CROPS largos
        from infrastructure.detectors.specialists import MAX_WIDE_CROPS
        motos = [{"label": "motorcycle", "confidence": 0.5 + i / 100, "bbox": [0.05 + i * 0.09, 0.5, 0.1 + i * 0.09, 0.7]}
                 for i in range(10)]
        hf = FakeONNX(0, 0.0)
        analyze_image(FRAME, motos, model("helmet", HELMET_CLASSES, hf), model("seatbelt", SEATBELT_CLASSES, FakeONNX(0, 0.0)))
        assert len(hf.crops) == 1 + 10 + MAX_WIDE_CROPS


class TestCintoSoNaParteDeCimaDoCarro:
    """Roda e farol não têm cinto: "sem cinto" na parte de baixo do carro é descartado."""

    CAR = {"label": "car", "category": "vehicle", "bbox": [0.2, 0.2, 0.8, 0.9]}   # 480 x 280 px

    def run(self, cy):
        sf = ByCallONNX({0: (0, 0.9, [0.5, cy])}, [[0, 0, 1, 1]])
        dets, _ = analyze_image(FRAME, [self.CAR], model("helmet", HELMET_CLASSES, FakeONNX(0, 0.0)),
                                model("seatbelt", SEATBELT_CLASSES, sf))
        return [d["label"] for d in dets if d["source_model"] == "seatbelt"]

    def test_motorista_no_para_brisa_fica(self):
        assert self.run(0.38) == ["person_without_seatbelt"]          # 26% da altura do carro

    def test_roda_ou_farol_sai(self):
        assert self.run(0.80) == []                                    # 86% da altura do carro

    def test_sem_carro_na_imagem_fica(self):
        sf = ByCallONNX({0: (0, 0.9, [0.5, 0.8])}, [[0, 0, 1, 1]])
        dets, _ = analyze_image(FRAME, [], model("helmet", HELMET_CLASSES, FakeONNX(0, 0.0)),
                                model("seatbelt", SEATBELT_CLASSES, sf))
        assert [d["label"] for d in dets] == ["person_without_seatbelt"]   # foto aproximada: sem carro do COCO

    def test_fila_de_frente_motorista_do_carro_da_frente_fica(self):
        # carro de trás (menor, encoberto) contém o motorista na base; no carro da frente ele está no alto
        frente = {"label": "car", "category": "vehicle", "bbox": [0.30, 0.50, 0.60, 0.90]}
        tras = {"label": "car", "category": "vehicle", "bbox": [0.35, 0.30, 0.58, 0.62]}
        sf = ByCallONNX({0: (0, 0.9, [0.45, 0.585])}, [[0, 0, 1, 1]])
        dets, _ = analyze_image(FRAME, [frente, tras], model("helmet", HELMET_CLASSES, FakeONNX(0, 0.0)),
                                model("seatbelt", SEATBELT_CLASSES, sf))
        assert [d["label"] for d in dets if d["source_model"] == "seatbelt"] == ["person_without_seatbelt"]

    def test_onibus_tem_limite_mais_folgado(self):
        bus = {"label": "bus", "category": "vehicle", "bbox": [0.2, 0.2, 0.8, 0.9]}
        sf = ByCallONNX({0: (0, 0.9, [0.5, 0.65])}, [[0, 0, 1, 1]])   # 64% da altura: carro descartaria
        dets, _ = analyze_image(FRAME, [bus], model("helmet", HELMET_CLASSES, FakeONNX(0, 0.0)),
                                model("seatbelt", SEATBELT_CLASSES, sf))
        assert [d["label"] for d in dets if d["source_model"] == "seatbelt"] == ["person_without_seatbelt"]
