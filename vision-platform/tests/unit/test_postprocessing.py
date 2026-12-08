"""
Testes unitários para as funções de pós-processamento dos detectores.

Estas funções são puras (sem I/O, sem dependência de modelo ONNX),
o que as torna ideais para testes rápidos e determinísticos.

Execute com:
    cd vision-platform/services/inference-service
    pytest ../../tests/unit/test_postprocessing.py -v
"""

import sys
import os

import numpy as np
import pytest

# Adiciona o inference-service ao path para importar módulos diretamente
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "../../services/inference-service"),
)

# Define variáveis de ambiente mínimas para que Settings não lance erro por RTSP_URL ausente
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_helmet_output(
    cx: float, cy: float, w: float, h: float,
    helmet_score: float, no_helmet_score: float,
) -> list:
    """
    Gera um output ONNX sintético para o modelo de capacete.
    Formato: [1, num_classes+4, num_anchors] com um único anchor.
    """
    # [cx, cy, w, h, score_helmet, score_no_helmet]
    row = np.array([[cx, cy, w, h, helmet_score, no_helmet_score]], dtype=np.float32)
    # Shape esperado pelo postprocess: (1, 6, 1) → transposto para (1, 6)
    output = row.T[np.newaxis, :]   # (1, 6, 1)
    return [output]


def _make_coco_output(
    cx: float, cy: float, w: float, h: float,
    class_scores: dict,
    num_classes: int = 80,
) -> list:
    """
    Gera um output ONNX sintético para o detector COCO.
    Formato: [1, num_classes+4, num_anchors] com um único anchor.
    """
    scores = np.zeros(num_classes, dtype=np.float32)
    for cls_id, score in class_scores.items():
        scores[cls_id] = score
    row = np.concatenate([[cx, cy, w, h], scores])
    output = row[:, np.newaxis][np.newaxis, :]  # (1, num_classes+4, 1)
    return [output]


# ──────────────────────────────────────────────────────────────────────────────
# Testes: postprocess_helmet
# ──────────────────────────────────────────────────────────────────────────────

from workers.helmet_worker import postprocess_helmet  # noqa: E402


class TestPostprocessHelmet:

    def test_detecta_capacete_com_confianca_suficiente(self):
        """Deve retornar detecção quando score de 'helmet' > threshold."""
        outputs = _make_helmet_output(
            cx=208, cy=208, w=96, h=96,
            helmet_score=0.85, no_helmet_score=0.10,
        )
        dets = postprocess_helmet(outputs, conf_threshold=0.5)

        assert len(dets) == 1
        assert dets[0]["label"] == "BikesHelmets"     # classes do modelo helmet-detect
        assert dets[0]["category"] == "motorcycle"
        assert dets[0]["confidence"] == pytest.approx(0.85, abs=1e-4)
        assert dets[0]["is_motorcycle"] is True   # toda caixa do helmet-detect é uma moto

    def test_detecta_sem_capacete(self):
        """Deve mapear BikesNoHelmets para a categoria helmet_violation."""
        outputs = _make_helmet_output(
            cx=208, cy=208, w=96, h=96,
            helmet_score=0.10, no_helmet_score=0.90,
        )
        dets = postprocess_helmet(outputs, conf_threshold=0.5)

        assert len(dets) == 1
        assert dets[0]["label"] == "BikesNoHelmets"
        assert dets[0]["category"] == "helmet_violation"

    def test_ignora_deteccao_abaixo_do_threshold(self):
        """Deve retornar lista vazia quando confiança < threshold."""
        outputs = _make_helmet_output(
            cx=208, cy=208, w=96, h=96,
            helmet_score=0.30, no_helmet_score=0.20,
        )
        dets = postprocess_helmet(outputs, conf_threshold=0.5)
        assert dets == []

    def test_retorna_vazio_para_output_nulo(self):
        """Deve retornar lista vazia para output None ou vazio."""
        assert postprocess_helmet([], conf_threshold=0.5) == []
        assert postprocess_helmet([None], conf_threshold=0.5) == []

    def test_bbox_normalizado_dentro_dos_limites(self):
        """Bbox normalizado deve estar sempre no intervalo [0, 1]."""
        # Coordenadas que extrapolam os limites do tensor
        outputs = _make_helmet_output(
            cx=0, cy=0, w=1000, h=1000,
            helmet_score=0.9, no_helmet_score=0.1,
        )
        dets = postprocess_helmet(outputs, conf_threshold=0.5)
        if dets:
            x1, y1, x2, y2 = dets[0]["bbox"]
            assert 0.0 <= x1 <= 1.0
            assert 0.0 <= y1 <= 1.0
            assert 0.0 <= x2 <= 1.0
            assert 0.0 <= y2 <= 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Testes: COCODetector.postprocess
# ──────────────────────────────────────────────────────────────────────────────

from infrastructure.detectors.coco_detector import COCODetector  # noqa: E402


class TestCOCODetectorPostprocess:
    """
    Testa o método postprocess do COCODetector sem carregar o modelo ONNX.
    Instancia diretamente usando mock da session para evitar I/O de arquivo.
    """

    @pytest.fixture
    def detector(self, mocker):
        """Cria um COCODetector com session ONNX mockada."""
        mock_session = mocker.MagicMock()
        mock_session.get_inputs.return_value = [mocker.MagicMock(name="images")]
        mocker.patch(
            "infrastructure.detectors.coco_detector.ort.InferenceSession",
            return_value=mock_session,
        )
        return COCODetector()

    def test_detecta_motocicleta(self, detector):
        """Class ID 3 (motorcycle) deve marcar is_motorcycle=True."""
        outputs = _make_coco_output(
            cx=320, cy=320, w=100, h=100,
            class_scores={3: 0.75},  # motorcycle
        )
        dets = detector.postprocess(outputs)
        assert len(dets) == 1
        assert dets[0]["label"] == "motorcycle"
        assert dets[0]["is_motorcycle"] is True
        assert dets[0]["category"] == "motorcycle"

    def test_detecta_carro(self, detector):
        """Class ID 2 (car) deve ser mapeado para categoria 'vehicle'."""
        outputs = _make_coco_output(
            cx=320, cy=320, w=200, h=150,
            class_scores={2: 0.80},  # car
        )
        dets = detector.postprocess(outputs)
        assert len(dets) == 1
        assert dets[0]["label"] == "car"
        assert dets[0]["category"] == "vehicle"
        assert dets[0]["is_motorcycle"] is False

    def test_detecta_pessoa(self, detector):
        """Class ID 0 (person) deve ser mapeado para categoria 'person'."""
        outputs = _make_coco_output(
            cx=100, cy=200, w=60, h=120,
            class_scores={0: 0.90},  # person
        )
        dets = detector.postprocess(outputs)
        assert len(dets) == 1
        assert dets[0]["label"] == "person"
        assert dets[0]["category"] == "person"

    def test_ignora_classe_abaixo_do_threshold(self, detector):
        """Detecção abaixo de COCO_CONFIDENCE_THRESHOLD deve ser ignorada."""
        outputs = _make_coco_output(
            cx=320, cy=320, w=100, h=100,
            class_scores={2: 0.10},  # score baixo
        )
        dets = detector.postprocess(outputs)
        assert dets == []

    def test_ignora_classe_nao_mapeada(self, detector):
        """Classes fora de COCO_CLASSES (ex: 50 - broccoli) não devem aparecer."""
        outputs = _make_coco_output(
            cx=320, cy=320, w=50, h=50,
            class_scores={50: 0.95},  # broccoli — não relevante para tráfego
        )
        dets = detector.postprocess(outputs)
        assert dets == []

    def test_bbox_normalizado_dentro_dos_limites(self, detector):
        """Bbox deve estar no intervalo [0, 1]."""
        outputs = _make_coco_output(
            cx=320, cy=320, w=1500, h=1500,
            class_scores={3: 0.9},
        )
        dets = detector.postprocess(outputs)
        if dets:
            x1, y1, x2, y2 = dets[0]["bbox"]
            assert 0.0 <= x1 <= 1.0
            assert 0.0 <= y1 <= 1.0
            assert 0.0 <= x2 <= 1.0
            assert 0.0 <= y2 <= 1.0
