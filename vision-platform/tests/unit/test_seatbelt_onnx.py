"""
Testes unitários para a integração ONNX do detector de cinto de segurança
(`ONNXDetector` + `seatbelt_worker`), utilizando sessões ONNX Runtime simuladas.
"""

import os
import queue
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "../../services/inference-service"),
)

os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from infrastructure.detectors.onnx_detector import ONNXDetector  # noqa: E402
from workers.seatbelt_worker import (  # noqa: E402
    postprocess_seatbelt,
    process_seatbelt_item,
    remap_crop_bbox_to_frame,
    seatbelt_worker,
)


def _make_mock_ort_session(
    input_name: str = "images",
    input_shape: list | tuple = (1, 3, 640, 640),
    output_name: str = "output0",
    output_shape: list | tuple = (1, 6, 8400),
    run_output: np.ndarray | None = None,
) -> MagicMock:
    """Cria uma sessão ONNX Runtime simulada com metadados compatíveis."""
    session = MagicMock()

    input_meta = MagicMock()
    input_meta.name = input_name
    input_meta.shape = list(input_shape)

    output_meta = MagicMock()
    output_meta.name = output_name
    output_meta.shape = list(output_shape)

    session.get_inputs.return_value = [input_meta]
    session.get_outputs.return_value = [output_meta]
    if run_output is not None:
        session.run.return_value = [run_output]
    return session


def _make_seatbelt_tensor_output(
    detections: list[tuple[float, float, float, float, float, float]],
    num_anchors: int = 8400,
) -> np.ndarray:
    """
    Gera tensor `[1, 6, num_anchors]` com detecções em pixels do tensor de entrada (640x640).
    Cada tupla: (cx, cy, w, h, score_cls0, score_cls1).
    """
    out = np.zeros((1, 6, num_anchors), dtype=np.float32)
    for idx, (cx, cy, w, h, s0, s1) in enumerate(detections):
        out[0, 0, idx] = cx
        out[0, 1, idx] = cy
        out[0, 2, idx] = w
        out[0, 3, idx] = h
        out[0, 4, idx] = s0
        out[0, 5, idx] = s1
    return out


class TestONNXDetectorLegacyCompatibility:

    def test_default_allow_mock_preserva_comportamento_legado(self, tmp_path):
        missing = str(tmp_path / "helmet_missing.onnx")
        detector = ONNXDetector(model_path=missing, input_width=416, input_height=416)
        assert detector.allow_mock is True
        assert detector.session is None
        outputs = detector.predict(np.zeros((120, 120, 3), dtype=np.uint8))
        assert len(outputs) == 1
        assert outputs[0].shape == (1, 6, 8400)
        # Mock legado mantém coordenadas normalizadas [0, 1]
        assert outputs[0][0, 0, 0] == pytest.approx(0.5)

    def test_preprocess_legado_preserva_ordem_bgr_sem_letterbox(self):
        session = _make_mock_ort_session(input_shape=(1, 3, 416, 416))
        detector = ONNXDetector(
            model_path="helmet.onnx",
            input_width=416,
            input_height=416,
            session=session,
        )
        # Frame BGR puro azul (canal 0 = 255)
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        frame[:, :, 0] = 255

        tensor = detector.preprocess(frame)
        assert tensor.shape == (1, 3, 416, 416)
        assert np.allclose(tensor[0, 0], 1.0)  # canal 0 continua B
        assert np.allclose(tensor[0, 2], 0.0)


class TestONNXDetectorSeatbeltPreprocessingAndContract:

    def test_preprocess_with_metadata_converte_bgr_para_rgb_e_normaliza(self):
        session = _make_mock_ort_session()
        detector = ONNXDetector(
            model_path="seatbelt.onnx",
            input_width=640,
            input_height=640,
            allow_mock=False,
            session=session,
        )

        # Frame BGR puro azul (B=255, G=0, R=0) -> em RGB deve ser [0, 0, 1]
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        frame[:, :, 0] = 255

        tensor, meta = detector.preprocess_with_metadata(
            frame, letterbox=True, convert_bgr_to_rgb=True
        )

        assert tensor.shape == (1, 3, 640, 640)
        assert tensor.dtype == np.float32
        assert np.allclose(tensor[0, 0], 0.0)  # R
        assert np.allclose(tensor[0, 1], 0.0)  # G
        assert np.allclose(tensor[0, 2], 1.0)  # B
        assert meta["pad_x"] == 0
        assert meta["pad_y"] == 0
        assert meta["scale_x"] == pytest.approx(1.0)
        assert meta["scale_y"] == pytest.approx(1.0)

    def test_preprocess_letterbox_preserva_aspect_ratio_e_metadados(self):
        session = _make_mock_ort_session()
        detector = ONNXDetector(
            model_path="seatbelt.onnx",
            input_width=640,
            input_height=640,
            allow_mock=False,
            session=session,
        )

        # Frame 320x640 (altura=320, largura=640): escala 1.0, pad_y=160 em cima e embaixo
        frame = np.full((320, 640, 3), 255, dtype=np.uint8)
        tensor, meta = detector.preprocess_with_metadata(frame, letterbox=True)

        assert tensor.shape == (1, 3, 640, 640)
        assert meta["orig_h"] == 320
        assert meta["orig_w"] == 640
        assert meta["resized_h"] == 320
        assert meta["resized_w"] == 640
        assert meta["pad_x"] == 0
        assert meta["pad_y"] == 160
        assert meta["scale_x"] == pytest.approx(1.0)
        assert meta["scale_y"] == pytest.approx(1.0)

        expected_pad = np.float32(114.0 / 255.0)
        assert tensor[0, 0, 0, 0] == pytest.approx(expected_pad, abs=1e-4)
        assert tensor[0, 0, 320, 320] == pytest.approx(1.0, abs=1e-4)

    def test_preprocess_rejeita_frame_invalido(self):
        session = _make_mock_ort_session()
        detector = ONNXDetector(
            model_path="seatbelt.onnx",
            input_width=640,
            input_height=640,
            allow_mock=False,
            session=session,
        )
        with pytest.raises(ValueError):
            detector.preprocess_with_metadata(np.zeros((640, 640), dtype=np.uint8))

    def test_valida_contrato_entrada_e_saida(self):
        session = _make_mock_ort_session(
            input_name="images",
            input_shape=(1, 3, 640, 640),
            output_name="output0",
            output_shape=(1, 6, 8400),
        )
        detector = ONNXDetector(
            model_path="seatbelt.onnx",
            input_width=640,
            input_height=640,
            allow_mock=False,
            session=session,
        )
        detector.validate_output_contract(expected_channels=6, expected_ndim=3)
        assert detector.input_name == "images"
        assert detector.output_names == ["output0"]

    def test_rejeita_contrato_entrada_incompativel(self):
        bad_input_session = _make_mock_ort_session(input_shape=(1, 3, 416, 416))
        with pytest.raises(ValueError, match="altura esperada 640"):
            ONNXDetector(
                model_path="seatbelt.onnx",
                input_width=640,
                input_height=640,
                allow_mock=False,
                session=bad_input_session,
            )

    @pytest.mark.parametrize("bad_shape", [(1, 8400, 6), (1, 5, 8400), (2, 6, 8400)])
    def test_rejeita_contrato_saida_incompativel(self, bad_shape):
        bad_output_session = _make_mock_ort_session(output_shape=bad_shape)
        detector = ONNXDetector(
            model_path="seatbelt.onnx",
            input_width=640,
            input_height=640,
            allow_mock=False,
            session=bad_output_session,
        )
        with pytest.raises(ValueError, match="Contrato de saída inválido"):
            detector.validate_output_contract(expected_channels=6, expected_ndim=3)


class TestModelFailureAndMockPolicy:

    def test_modelo_ausente_falha_quando_allow_mock_false(self, tmp_path):
        missing_path = str(tmp_path / "inexistente_seatbelt.onnx")
        with pytest.raises(FileNotFoundError):
            ONNXDetector(
                model_path=missing_path,
                input_width=640,
                input_height=640,
                allow_mock=False,
            )

    def test_falha_ao_abrir_modelo_lanca_runtime_error_quando_allow_mock_false(self, tmp_path):
        corrupt_path = tmp_path / "corrupt.onnx"
        corrupt_path.write_bytes(b"not-an-onnx")

        with patch(
            "infrastructure.detectors.onnx_detector.ort.InferenceSession",
            side_effect=RuntimeError("invalid protobuf"),
        ):
            with pytest.raises(RuntimeError, match="Falha ao carregar modelo ONNX"):
                ONNXDetector(
                    model_path=str(corrupt_path),
                    input_width=640,
                    input_height=640,
                    allow_mock=False,
                )

    def test_seatbelt_worker_encerra_sem_emitir_mocks_quando_modelo_falha(self):
        v_queue: queue.Queue = queue.Queue()
        d_queue: queue.Queue = queue.Queue()
        v_queue.put({"frame": np.zeros((100, 100, 3), dtype=np.uint8)})

        with patch(
            "workers.seatbelt_worker.ONNXDetector",
            side_effect=FileNotFoundError("seatbelt.onnx ausente"),
        ):
            seatbelt_worker(v_queue, d_queue)

        assert d_queue.empty()
        assert v_queue.qsize() == 1


class TestSeatbeltPostprocessing:

    def test_identifica_classes_sem_cinto_e_com_cinto_em_pixels(self):
        raw = _make_seatbelt_tensor_output([
            # Classe 0: person_without_seatbelt no centro-esquerdo (cx=160, cy=320, w=128, h=256)
            (160.0, 320.0, 128.0, 256.0, 0.91, 0.05),
            # Classe 1: person_with_seatbelt no centro-direito (cx=480, cy=320, w=128, h=256)
            (480.0, 320.0, 128.0, 256.0, 0.08, 0.87),
        ])

        dets = postprocess_seatbelt([raw], conf_threshold=0.5, input_width=640, input_height=640)

        assert len(dets) == 2
        by_label = {d["label"]: d for d in dets}

        assert "person_without_seatbelt" in by_label
        no_sb = by_label["person_without_seatbelt"]
        assert no_sb["class_id"] == 0
        assert no_sb["category"] == "seatbelt_violation"
        assert no_sb["confidence"] == pytest.approx(0.91, abs=1e-4)
        assert no_sb["bbox"] == pytest.approx([0.15, 0.30, 0.35, 0.70], abs=1e-5)

        assert "person_with_seatbelt" in by_label
        with_sb = by_label["person_with_seatbelt"]
        assert with_sb["class_id"] == 1
        assert with_sb["category"] == "seatbelt_ok"
        assert with_sb["bbox"] == pytest.approx([0.65, 0.30, 0.85, 0.70], abs=1e-5)

    def test_aceita_layout_2d_6_por_N(self):
        raw_2d = _make_seatbelt_tensor_output([
            (320.0, 320.0, 128.0, 128.0, 0.89, 0.10),
        ])[0]
        assert raw_2d.shape == (6, 8400)
        dets = postprocess_seatbelt([raw_2d], conf_threshold=0.5)
        assert len(dets) == 1
        assert dets[0]["label"] == "person_without_seatbelt"

    @pytest.mark.parametrize(
        "bad_tensor",
        [
            np.zeros((1, 8400, 6), dtype=np.float32),
            np.zeros((8400, 6), dtype=np.float32),
            np.zeros((1, 5, 8400), dtype=np.float32),
            np.zeros((1, 7, 8400), dtype=np.float32),
            np.zeros((2, 6, 8400), dtype=np.float32),
            np.zeros((1, 6, 0), dtype=np.float32),
            np.zeros((6,), dtype=np.float32),
            np.zeros((1, 1, 6, 8400), dtype=np.float32),
        ],
    )
    def test_rejeita_explicitamente_layouts_incompativeis(self, bad_tensor):
        with pytest.raises(ValueError, match="Layout de saída inválido"):
            postprocess_seatbelt([bad_tensor], conf_threshold=0.5)

    def test_desfaz_letterbox_na_reversao_de_coordenadas(self):
        # Crop original 640x320 -> letterbox 640x640 com pad_y=160, scale=1.0
        meta = {
            "orig_h": 320,
            "orig_w": 640,
            "pad_x": 0,
            "pad_y": 160,
            "scale_x": 1.0,
            "scale_y": 1.0,
        }
        raw = _make_seatbelt_tensor_output([
            (320.0, 320.0, 320.0, 160.0, 0.88, 0.02),
        ])

        dets = postprocess_seatbelt([raw], conf_threshold=0.5, preprocess_meta=meta)
        assert len(dets) == 1
        assert dets[0]["bbox"] == pytest.approx([0.25, 0.25, 0.75, 0.75], abs=1e-5)

    def test_nms_suprime_caixas_sobrepostas_da_mesma_classe(self):
        raw = _make_seatbelt_tensor_output([
            (320.0, 320.0, 100.0, 100.0, 0.90, 0.05),
            (324.0, 322.0, 100.0, 100.0, 0.75, 0.05),
            (100.0, 100.0, 80.0, 80.0, 0.80, 0.05),
        ])

        dets = postprocess_seatbelt([raw], conf_threshold=0.5, iou_threshold=0.45)
        assert len(dets) == 2
        confs = [d["confidence"] for d in dets]
        assert confs == pytest.approx([0.90, 0.80], abs=1e-4)

    def test_nms_class_aware_nao_suprime_classes_diferentes_sobrepostas(self):
        # Duas detecções com exatamente a mesma caixa (IoU = 1.0), mas classes distintas
        raw = _make_seatbelt_tensor_output([
            (320.0, 320.0, 160.0, 200.0, 0.92, 0.10),  # classe 0: sem cinto
            (320.0, 320.0, 160.0, 200.0, 0.12, 0.85),  # classe 1: com cinto
        ])

        dets = postprocess_seatbelt([raw], conf_threshold=0.5, iou_threshold=0.45)
        assert len(dets) == 2
        assert {d["class_id"] for d in dets} == {0, 1}
        assert {d["label"] for d in dets} == {"person_without_seatbelt", "person_with_seatbelt"}

    def test_ignora_abaixo_do_threshold_e_clampa_limites(self):
        raw = _make_seatbelt_tensor_output([
            (320.0, 320.0, 100.0, 100.0, 0.30, 0.20),
            (10.0, 10.0, 100.0, 100.0, 0.80, 0.10),
        ])
        dets = postprocess_seatbelt([raw], conf_threshold=0.5)
        assert len(dets) == 1
        x1, y1, x2, y2 = dets[0]["bbox"]
        assert 0.0 <= x1 < x2 <= 1.0
        assert 0.0 <= y1 < y2 <= 1.0

    def test_retorna_vazio_para_saida_nula(self):
        assert postprocess_seatbelt([], conf_threshold=0.5) == []
        assert postprocess_seatbelt([None], conf_threshold=0.5) == []


class TestRemapAndPipelineIntegration:

    def test_remap_crop_bbox_para_frame_original_com_offsets_reais(self):
        remapped = remap_crop_bbox_to_frame(
            crop_rel_bbox=[0.25, 0.50, 0.75, 1.0],
            crop_bbox=(384, 368, 1056, 820),
            orig_shape=(1080, 1920),
        )
        assert remapped == pytest.approx(
            [552 / 1920, 594 / 1080, 888 / 1920, 820 / 1080],
            abs=1e-6,
        )

    def test_remap_recorte_na_borda_do_frame(self):
        # Recorte colado na borda esquerda e inferior: (0, 600, 300, 1000) em frame 1000x1000
        remapped = remap_crop_bbox_to_frame(
            crop_rel_bbox=[0.0, 0.5, 0.5, 1.0],
            crop_bbox=(0, 600, 300, 1000),
            orig_shape=(1000, 1000),
        )
        assert remapped == pytest.approx([0.0, 0.8, 0.15, 1.0], abs=1e-6)

    @pytest.mark.parametrize(
        "bad_crop_bbox,bad_orig_shape",
        [
            (None, (1080, 1920)),
            ((0, 0, 200, 200), None),
            ((0, 0, 200), (1080, 1920)),
            ((-10, 0, 200, 200), (1080, 1920)),
            ((0, 0, 2000, 200), (1080, 1920)),
            ((200, 0, 100, 200), (1080, 1920)),
            ((0, 0, 200, 200), (0, 1920)),
            (("a", "b", "c", "d"), (1080, 1920)),
        ],
    )
    def test_remap_rejeita_metadados_ausentes_ou_invalidos(self, bad_crop_bbox, bad_orig_shape):
        with pytest.raises(ValueError):
            remap_crop_bbox_to_frame(
                crop_rel_bbox=[0.2, 0.2, 0.8, 0.8],
                crop_bbox=bad_crop_bbox,
                orig_shape=bad_orig_shape,
            )

    def test_process_seatbelt_item_rejeita_item_sem_crop_bbox_mesmo_com_vehicle_bbox(self):
        raw_out = _make_seatbelt_tensor_output([
            (320.0, 320.0, 200.0, 200.0, 0.90, 0.05),
        ])
        mock_session = _make_mock_ort_session(run_output=raw_out)
        detector = ONNXDetector(
            model_path="/models/seatbelt.onnx",
            input_width=640,
            input_height=640,
            allow_mock=False,
            session=mock_session,
        )

        item = {
            "frame_id": "frame-no-meta",
            "frame": np.zeros((200, 200, 3), dtype=np.uint8),
            "timestamp": 1.0,
            "camera_id": "cam-01",
            "vehicle_bbox": [0.2, 0.2, 0.6, 0.6],
            # crop_bbox e orig_shape ausentes propositalmente
        }

        with pytest.raises(ValueError, match="crop_bbox"):
            process_seatbelt_item(detector, item, conf_threshold=0.5)
        assert mock_session.run.call_count == 0

    def test_process_seatbelt_item_rejeita_frame_com_dimensao_divergente_de_crop_bbox(self):
        mock_session = _make_mock_ort_session()
        detector = ONNXDetector(
            model_path="/models/seatbelt.onnx",
            input_width=640,
            input_height=640,
            allow_mock=False,
            session=mock_session,
        )

        item = {
            "frame_id": "frame-mismatch",
            "frame": np.zeros((100, 100, 3), dtype=np.uint8),
            "timestamp": 1.0,
            "camera_id": "cam-01",
            "crop_bbox": (10, 10, 210, 210),  # espera 200x200
            "orig_shape": (800, 1000),
        }

        with pytest.raises(ValueError, match="Dimensões do recorte"):
            process_seatbelt_item(detector, item, conf_threshold=0.5)
        assert mock_session.run.call_count == 0

    def test_process_seatbelt_item_fluxo_completo_com_sessao_onnx_simulada(self):
        crop = np.zeros((320, 640, 3), dtype=np.uint8)
        crop[:, :, 2] = 200

        raw_out = _make_seatbelt_tensor_output([
            (320.0, 320.0, 320.0, 160.0, 0.93, 0.04),
        ])
        mock_session = _make_mock_ort_session(run_output=raw_out)

        detector = ONNXDetector(
            model_path="/models/seatbelt.onnx",
            input_width=640,
            input_height=640,
            allow_mock=False,
            session=mock_session,
        )

        item = {
            "frame_id": "frame-123",
            "frame": crop,
            "timestamp": 1234.5,
            "camera_id": "cam-01",
            "vehicle_bbox": [0.25, 0.15, 0.79, 0.50],
            "crop_bbox": (200, 100, 840, 420),
            "orig_shape": (800, 1000),
        }

        dets, latency_ms = process_seatbelt_item(detector, item, conf_threshold=0.5)

        assert latency_ms >= 0.0
        assert mock_session.run.call_count == 1
        feed_dict = mock_session.run.call_args[0][1]
        assert "images" in feed_dict
        assert feed_dict["images"].shape == (1, 3, 640, 640)

        assert len(dets) == 1
        assert dets[0]["label"] == "person_without_seatbelt"
        assert dets[0]["category"] == "seatbelt_violation"
        assert dets[0]["bbox"] == pytest.approx([0.36, 0.225, 0.68, 0.425], abs=1e-5)
