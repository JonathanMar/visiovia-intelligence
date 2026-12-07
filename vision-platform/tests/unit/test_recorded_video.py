"""
Testes do modo "vídeo gravado" no Live:
  - vídeos em VIDEOS_DIR aparecem como câmeras 'video:<arquivo>'
  - o rastreador mede velocidade pelo tempo do frame (não pelo relógio)
  - o loop encerra sozinho no fim do vídeo e marca finished=True
"""

import os
import sys
import time

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

import api.live as live  # noqa: E402
from api.live import CentroidTracker  # noqa: E402
from core.settings import settings  # noqa: E402


def _write_video(path, n_frames=12, fps=10.0, size=(160, 120)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), 40, np.uint8)
        cv2.rectangle(frame, (10 + i * 5, 40), (40 + i * 5, 70), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


class TestVideoCameras:

    def test_lista_videos_da_pasta(self, monkeypatch, tmp_path):
        (tmp_path / "rua.MOV").write_bytes(b"x")
        (tmp_path / "notas.txt").write_text("ignorar")
        monkeypatch.setattr(settings, "VIDEOS_DIR", str(tmp_path))
        cams = live._available_cameras()
        assert cams["video:rua.MOV"]["url"] == f"file:{tmp_path / 'rua.MOV'}"
        assert "video:notas.txt" not in cams
        assert set(live.PUBLIC_CAMERAS) <= set(cams)

    def test_pasta_inexistente_nao_quebra(self, monkeypatch, tmp_path):
        monkeypatch.setattr(settings, "VIDEOS_DIR", str(tmp_path / "nao_existe"))
        assert live._available_cameras() == live.PUBLIC_CAMERAS


class TestTrackerVideoClock:

    def test_velocidade_usa_tempo_do_frame(self):
        """Mesmo deslocamento em 0,1 s de vídeo → mesma velocidade, não importa o relógio."""
        line = [0.0, 0.9, 1.0, 0.9]
        det = lambda x: [{"label": "car", "category": "vehicle", "confidence": 0.9, "bbox": [x, 0.4, x + 0.1, 0.5]}]

        def run(wall_pause):
            t = CentroidTracker()
            t.update(det(0.10), 1000, 1000, line, dist_meters=100.0, now=50.0)
            time.sleep(wall_pause)  # relógio anda; o tempo do vídeo não
            return t.update(det(0.11), 1000, 1000, line, dist_meters=100.0, now=50.1)[0]["speed_kmh"]

        fast, slow = run(0.0), run(0.2)
        assert fast == slow
        # 10 px = 1 m em 0,1 s = 36 km/h; 1ª medida passa pelo EMA (0,7·36 + 0,3·0)
        assert fast == pytest.approx(0.7 * 36.0, abs=0.5)


class TestRecordedLoop:

    def test_loop_termina_no_fim_do_video(self, monkeypatch, tmp_path):
        video = tmp_path / "clip.mp4"
        _write_video(video, n_frames=12)

        class FakeDetector:
            session = object()
            def detect(self, frame):
                return []

        monkeypatch.setattr(live, "_get_detector", lambda: FakeDetector())
        monkeypatch.setattr(settings, "VIDEO_REALTIME", False)
        monkeypatch.setattr(live, "SessionLocal", None)  # nada é salvo sem detecções
        monkeypatch.setitem(live._live_state, "running", True)
        monkeypatch.setitem(live._live_state, "camera_id", "video:clip.mp4")
        monkeypatch.setitem(live._live_state, "finished", False)

        live._live_processing_loop(f"file:{video}", "video:clip.mp4")

        assert live._live_state["finished"] is True
        assert live._live_state["running"] is False
        assert live._live_state["frames_processed"] == 12
        assert live._live_state["video_total_frames"] == 12
