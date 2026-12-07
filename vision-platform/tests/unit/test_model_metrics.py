"""Testes de api/model_metrics.py (precisão por modelo a partir da validação humana)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from api.model_metrics import model_of, summarize_validations, wilson_interval  # noqa: E402


class TestWilson:

    def test_valores_de_referencia(self):
        # 8/10: IC de Wilson 95% ≈ 49,0% – 94,3%
        assert wilson_interval(8, 10) == (49.0, 94.3)
        # 45/50: ≈ 78,6% – 95,7%
        assert wilson_interval(45, 50) == (78.6, 95.7)

    def test_extremos(self):
        lo, hi = wilson_interval(10, 10)
        assert hi == 100.0 and 65 < lo < 75                 # 100% observado ainda tem incerteza
        assert wilson_interval(0, 0) == (None, None)


class TestModelOf:

    @pytest.mark.parametrize("src, cat, lab, expected", [
        ("radar-virtual", "vehicle", "car", "coco"),
        ("coco_upload", "person", "person", "coco"),
        ("helmet-live", "helmet_violation", "BikesNoHelmets", "helmet"),
        ("helmet", "motorcycle", "BikesHelmets", "helmet"),
        ("seatbelt", "seatbelt_ok", "person_with_seatbelt", "seatbelt"),
        ("seatbelt-live", "seatbelt_violation", "person_without_seatbelt", "seatbelt"),
        ("line-wrong-way", "wrong_way_violation", "bus", "wrong_way"),
        (None, "helmet_violation", None, "helmet"),
    ])
    def test_classificacao(self, src, cat, lab, expected):
        assert model_of(src, cat, lab) == expected


class TestSummary:

    ROWS = [
        ("radar-virtual", "vehicle", "car", True, 40), ("radar-virtual", "vehicle", "car", False, 10),
        ("radar-virtual", "person", "person", True, 5), ("radar-virtual", "person", "person", None, 7),
        ("helmet-live", "helmet_violation", "BikesNoHelmets", True, 3),
        ("helmet-live", "helmet_violation", "BikesNoHelmets", False, 1),
        ("helmet", "motorcycle", "BikesHelmets", True, 2),
    ]

    def test_totais_e_classes(self):
        out = {m["model"]: m for m in summarize_validations(self.ROWS)}
        coco = out["coco"]
        assert (coco["validated"], coco["correct"], coco["pending"]) == (55, 45, 7)
        assert coco["precision_pct"] == pytest.approx(81.8)
        assert coco["reliable"] is True
        cats = {c["category"]: c for c in coco["by_category"]}
        assert cats["vehicle"]["precision_pct"] == 80.0 and cats["person"]["pending"] == 7

        helmet = out["helmet"]
        assert (helmet["validated"], helmet["correct"]) == (6, 5)
        assert helmet["reliable"] is False                           # n < 30
        assert {c["category"] for c in helmet["by_category"]} == {"helmet_violation", "helmet_ok"}

    def test_modelos_sem_validacao_aparecem_vazios(self):
        out = {m["model"]: m for m in summarize_validations(self.ROWS)}
        assert out["seatbelt"]["validated"] == 0 and out["seatbelt"]["precision_pct"] is None
        assert out["wrong_way"]["offline"] is None
        assert out["helmet"]["offline"]["map50"] == 0.663
