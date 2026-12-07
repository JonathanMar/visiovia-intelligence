"""
Testes unitários de regressão para o `primary_worker` e sua integração geométrica
com `RoadDetector.crop_to_road()`:
- Correção matemática de `_adjust_bbox_to_original`
- Alinhamento exato entre `RoadDetector.crop_to_road()`, `crop_origin` e `crop_shape`
- Metadados reais do recorte de veículo (`crop_bbox`, `orig_shape`)
- Preservação do contrato de `_crop_motorcycle_region`
"""

import os
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "../../services/inference-service"),
)

os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from infrastructure.detectors.road_detector import RoadDetector  # noqa: E402
from workers.primary_worker import (  # noqa: E402
    _adjust_bbox_to_original,
    _crop_motorcycle_region,
    _crop_vehicle_region_with_metadata,
    _prepare_road_crop,
)


def _make_coordinate_indexed_frame(height: int, width: int) -> np.ndarray:
    """Cria imagem sintética onde cada pixel codifica unicamente sua posição (y, x)."""
    ys = np.arange(height, dtype=np.int32)[:, None]
    xs = np.arange(width, dtype=np.int32)[None, :]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = (xs % 251).astype(np.uint8)
    frame[:, :, 1] = (ys % 251).astype(np.uint8)
    frame[:, :, 2] = ((xs + ys) % 251).astype(np.uint8)
    return frame


def _make_road_detector() -> RoadDetector:
    with patch(
        "infrastructure.detectors.road_detector.ort.InferenceSession",
        side_effect=FileNotFoundError("sem modelo em teste unitário"),
    ):
        return RoadDetector()


class TestAdjustBboxToOriginal:

    def test_converte_coordenadas_com_offset_e_dimensoes_reais_do_crop(self):
        orig_shape = (1080, 1920)
        crop_origin = (200, 400)
        crop_shape = (500, 1000)

        adjusted = _adjust_bbox_to_original(
            crop_bbox=[0.1, 0.2, 0.5, 0.8],
            crop_origin=crop_origin,
            orig_shape=orig_shape,
            crop_shape=crop_shape,
        )

        assert adjusted == pytest.approx(
            [300 / 1920, 500 / 1080, 700 / 1920, 800 / 1080],
            abs=1e-6,
        )

    def test_regressao_nao_depende_de_cx2_menos_cx1_como_largura_do_crop(self):
        orig_shape = (1000, 1000)
        crop_origin = (100, 200)
        crop_shape = (600, 800)

        adjusted = _adjust_bbox_to_original(
            crop_bbox=[0.5, 0.5, 0.6, 0.6],
            crop_origin=crop_origin,
            orig_shape=orig_shape,
            crop_shape=crop_shape,
        )

        assert adjusted == pytest.approx([0.5, 0.5, 0.58, 0.56], abs=1e-6)

    def test_preserva_coordenadas_sem_offset_quando_crop_e_frame_inteiro(self):
        adjusted = _adjust_bbox_to_original(
            crop_bbox=[0.12, 0.34, 0.56, 0.78],
            crop_origin=(0, 0),
            orig_shape=(720, 1280),
            crop_shape=(720, 1280),
        )
        assert adjusted == pytest.approx([0.12, 0.34, 0.56, 0.78], abs=1e-6)

    def test_clampa_coordenadas_nos_limites_do_frame(self):
        adjusted = _adjust_bbox_to_original(
            crop_bbox=[-0.2, 0.0, 1.5, 1.2],
            crop_origin=(0, 500),
            orig_shape=(1000, 1000),
            crop_shape=(600, 1000),
        )
        assert adjusted == [0.0, 0.5, 1.0, 1.0]


class TestRoadDetectorCropGeometry:

    def test_road_crop_com_padding_interno_alinha_pixel_a_pixel(self):
        road_detector = _make_road_detector()
        frame = _make_coordinate_indexed_frame(600, 800)
        # Região interna sem encostar nas bordas com padding=0.05 (pad_w=40, pad_h=30)
        road_bbox = [0.25, 0.40, 0.75, 0.80]

        road_crop, (ox, oy), (ch, cw) = _prepare_road_crop(
            road_detector, frame, road_bbox, padding=0.05
        )

        # x1 = 200 - 40 = 160, y1 = 240 - 30 = 210, x2 = 600 + 40 = 640, y2 = 480 + 30 = 510
        assert (ox, oy) == (160, 210)
        assert (ch, cw) == (300, 480)
        assert np.array_equal(road_crop, frame[oy : oy + ch, ox : ox + cw])

        # Detecção no centro do road_crop [0.25, 0.25, 0.75, 0.75] -> frame [280..520]/800, [285..435]/600
        orig_bbox = _adjust_bbox_to_original(
            [0.25, 0.25, 0.75, 0.75],
            crop_origin=(ox, oy),
            orig_shape=(600, 800),
            crop_shape=(ch, cw),
        )
        assert orig_bbox == pytest.approx(
            [280 / 800, 285 / 600, 520 / 800, 435 / 600],
            abs=1e-6,
        )

    def test_road_crop_com_clamp_nas_bordas_alinha_pixel_a_pixel(self):
        road_detector = _make_road_detector()
        frame = _make_coordinate_indexed_frame(500, 1000)
        # Borda esquerda e inferior sofrem clamp (x1_px -> 0, y2_px -> 500)
        road_bbox = [0.02, 0.50, 0.60, 0.98]

        road_crop, (ox, oy), (ch, cw) = _prepare_road_crop(
            road_detector, frame, road_bbox, padding=0.05
        )

        assert (ox, oy) == (0, 225)
        assert (ch, cw) == (275, 650)
        assert np.array_equal(road_crop, frame[oy : oy + ch, ox : ox + cw])

    def test_road_crop_fallback_frame_completo_zera_offsets(self):
        road_detector = _make_road_detector()
        frame = _make_coordinate_indexed_frame(400, 600)
        # Região minúscula (6x4px + padding de 30x20px -> 66x44? h < 64) força fallback
        road_bbox = [0.50, 0.50, 0.51, 0.51]

        road_crop, (ox, oy), (ch, cw) = _prepare_road_crop(
            road_detector, frame, road_bbox, padding=0.05
        )

        assert (ox, oy) == (0, 0)
        assert (ch, cw) == (400, 600)
        assert np.array_equal(road_crop, frame)

        orig_bbox = _adjust_bbox_to_original(
            [0.1, 0.2, 0.3, 0.4],
            crop_origin=(ox, oy),
            orig_shape=(400, 600),
            crop_shape=(ch, cw),
        )
        assert orig_bbox == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=1e-6)


class TestVehicleCropMetadata:

    def test_crop_normal_retorna_crop_bbox_absoluto_e_orig_shape(self):
        frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
        crop, crop_bbox, orig_shape = _crop_vehicle_region_with_metadata(
            frame, [0.3, 0.4, 0.5, 0.6], padding=0.2
        )

        assert orig_shape == (1000, 1000)
        assert crop_bbox == (260, 360, 540, 640)
        assert crop.shape[:2] == (280, 280)

    def test_crop_na_borda_clampa_para_limites_do_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        crop, crop_bbox, orig_shape = _crop_vehicle_region_with_metadata(
            frame, [0.0, 0.0, 0.95, 0.95], padding=0.2
        )

        assert orig_shape == (480, 640)
        assert crop_bbox == (0, 0, 640, 480)
        assert crop.shape[:2] == (480, 640)

    def test_fallback_para_frame_inteiro_quando_crop_menor_que_64px(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        crop, crop_bbox, orig_shape = _crop_vehicle_region_with_metadata(
            frame, [0.5, 0.5, 0.515, 0.52], padding=0.2
        )

        assert orig_shape == (480, 640)
        assert crop_bbox == (0, 0, 640, 480)
        assert crop.shape[:2] == (480, 640)

    def test_preserva_contrato_de_crop_motorcycle_region(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        crop = _crop_motorcycle_region(frame, [0.2, 0.2, 0.5, 0.6])
        assert isinstance(crop, np.ndarray)
        assert crop.ndim == 3
