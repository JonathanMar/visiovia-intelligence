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
        monkeypatch.setattr(live, "_make_helmet_checker", lambda: None)
        monkeypatch.setattr(live, "_make_seatbelt_checker", lambda: None)
        monkeypatch.setitem(live._live_state, "running", True)
        monkeypatch.setitem(live._live_state, "camera_id", "video:clip.mp4")
        monkeypatch.setitem(live._live_state, "finished", False)

        live._live_processing_loop(f"file:{video}", "video:clip.mp4")

        assert live._live_state["finished"] is True
        assert live._live_state["running"] is False
        assert live._live_state["frames_processed"] == 12
        assert live._live_state["video_total_frames"] == 12


class TestLineEventsInLive:
    """Linha virtual com sentido integrada ao loop do Live (vídeo gravado)."""

    W, H, N = 320, 240, 30

    def _run(self, monkeypatch, tmp_path, pan_px_per_frame=0, allowed=None, label="car", helmet_checker=None, seatbelt_checker=None):
        rng = np.random.default_rng(3)
        bg = cv2.GaussianBlur((rng.random((self.H, self.W, 3)) * 255).astype(np.uint8), (5, 5), 0)
        car = np.full((50, 70, 3), (30, 30, 200), np.uint8)
        cv2.rectangle(car, (8, 8), (62, 42), (240, 240, 240), 3)
        boxes = []
        video = tmp_path / "linha.mp4"
        wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (self.W, self.H))
        for i in range(self.N):                       # carro desce de y=20 a y≈194 (cruza y=120)
            f = np.roll(bg, pan_px_per_frame * i, axis=1).copy()
            y = 20 + 6 * i
            f[y:y + 50, 125:195] = car[:min(50, self.H - y)]
            boxes.append([125 / self.W, y / self.H, 195 / self.W, min(y + 50, self.H) / self.H])
            wr.write(f)
        wr.release()

        class FakeDetector:
            session = object()
            calls = 0
            def detect(self, frame):
                b = boxes[min(FakeDetector.calls, len(boxes) - 1)]
                FakeDetector.calls += 1
                return [{"label": label, "category": "vehicle", "confidence": 0.9, "bbox": list(b)}]

        saved = self.saved = []

        class FakeSession:
            def add(self, obj): saved.append(obj)
            def commit(self): pass
            def close(self): pass

        monkeypatch.setattr(live, "_get_detector", lambda: FakeDetector())
        monkeypatch.setattr(settings, "VIDEO_REALTIME", False)
        monkeypatch.setattr(live, "SessionLocal", FakeSession)
        monkeypatch.setattr(live, "_make_helmet_checker", lambda: helmet_checker)
        monkeypatch.setattr(live, "_make_seatbelt_checker", lambda: seatbelt_checker)
        monkeypatch.setattr(live, "save_frame", lambda *a, **k: None)
        for k, v in {"running": True, "camera_id": "video:linha.mp4", "finished": False,
                     "line_coords": [0.0, 0.5, 1.0, 0.5], "line_events": [],
                     "line_direction_counts": {}, "camera_unstable_ratio": 0.0,
                     "allowed_direction": allowed, "wrong_way_count": 0}.items():
            monkeypatch.setitem(live._live_state, k, v)
        live._live_processing_loop(f"file:{video}", "video:linha.mp4")
        return live._live_state

    def test_camera_parada_registra_um_evento_com_sentido(self, monkeypatch, tmp_path):
        st = self._run(monkeypatch, tmp_path)
        assert st["finished"] is True
        assert st["line_direction_counts"] == {"descendo": 1}
        (ev,) = st["line_events"]
        assert ev["classe"] == "car" and ev["sentido"] == "descendo" and ev["linha"] == "linha"
        assert 10 <= ev["frame"] <= 20 and ev["tempo_s"] == pytest.approx(ev["frame"] / 10.0, abs=0.01)
        assert st["camera_unstable_ratio"] < 0.3

        status = live.live_status()
        assert status["line_direction_counts"] == {"descendo": 1}
        assert status["line_events_total"] == 1
        csv_text = live.live_line_events(format="csv").body.decode()
        assert csv_text.splitlines()[0] == "camera_id,linha,track_id,classe,sentido,frame,tempo_s,infracao,sentido_permitido"
        assert ",car,descendo," in csv_text.splitlines()[1]

    def test_camera_em_movimento_nao_registra_evento(self, monkeypatch, tmp_path):
        st = self._run(monkeypatch, tmp_path, pan_px_per_frame=6)
        assert st["line_events"] == []
        assert st["camera_unstable_ratio"] > 0.9

    def test_contramao_gera_infracao_com_snapshot(self, monkeypatch, tmp_path):
        st = self._run(monkeypatch, tmp_path, allowed="subindo")   # o carro desce
        assert st["wrong_way_count"] == 1
        (ev,) = st["line_events"]
        assert ev["sentido"] == "descendo" and ev["infracao"] is True and ev["sentido_permitido"] == "subindo"
        ww = [o for o in self.saved if o.category == "wrong_way_violation"]
        assert len(ww) == 1
        assert ww[0].source_model == "line-wrong-way" and ww[0].label == "car"
        assert live.live_status()["wrong_way_count"] == 1
        row = live.live_line_events(format="csv").body.decode().splitlines()[1]
        assert row.endswith(",contramao,subindo")

    def test_sentido_permitido_nao_gera_infracao(self, monkeypatch, tmp_path):
        st = self._run(monkeypatch, tmp_path, allowed="descendo")
        assert st["wrong_way_count"] == 0
        assert st["line_events"][0]["infracao"] is False
        assert not [o for o in self.saved if o.category == "wrong_way_violation"]

    def test_sem_regra_nao_gera_infracao(self, monkeypatch, tmp_path):
        st = self._run(monkeypatch, tmp_path, allowed=None)
        assert st["wrong_way_count"] == 0 and st["line_events"][0]["infracao"] is False

    def test_regra_de_outra_orientacao_e_ignorada(self, monkeypatch, tmp_path):
        """Linha horizontal só tem descendo/subindo: 'para a direita' não se aplica."""
        st = self._run(monkeypatch, tmp_path, allowed="para a direita")
        assert st["wrong_way_count"] == 0


class TestDirectionEndpoint:

    def test_define_e_remove(self, monkeypatch):
        monkeypatch.setitem(live._live_state, "allowed_direction", None)
        r = live.update_direction_config(live.DirectionConfigRequest(allowed="subindo"))
        assert r["allowed_direction"] == "subindo" and live._live_state["allowed_direction"] == "subindo"
        r = live.update_direction_config(live.DirectionConfigRequest(allowed=None))
        assert r["allowed_direction"] is None

    def test_rejeita_sentido_invalido(self, monkeypatch):
        monkeypatch.setitem(live._live_state, "allowed_direction", None)
        r = live.update_direction_config(live.DirectionConfigRequest(allowed="norte"))
        assert r.status_code == 422 and live._live_state["allowed_direction"] is None


class TestHelmetInLive:

    def test_moto_sem_capacete_gera_um_registro_com_snapshot(self, monkeypatch, tmp_path):
        from infrastructure.detectors.helmet_live import LiveHelmetChecker
        import numpy as np

        class AlwaysNoHelmet:
            def predict_with_metadata(self, crop):
                out = np.zeros((1, 6, 10), np.float32); out[0, 5, 3] = 0.9
                return [out], {}

        hc = LiveHelmetChecker(detector=AlwaysNoHelmet(), conf=0.4, every_n=2, min_votes=3, min_box_px=10)
        t = TestLineEventsInLive()
        st = t._run(monkeypatch, tmp_path, label="motorcycle", helmet_checker=hc)
        assert st["helmet_enabled"] is True
        assert st["helmet_counts"] == {"com_capacete": 0, "sem_capacete": 1}
        hv = [o for o in t.saved if o.category == "helmet_violation"]
        assert len(hv) == 1 and hv[0].source_model == "helmet-live" and hv[0].label == "BikesNoHelmets"
        assert live.live_status()["helmet_counts"]["sem_capacete"] == 1


class TestSeatbeltInLive:

    def test_carro_sem_cinto_gera_um_registro(self, monkeypatch, tmp_path):
        from infrastructure.detectors.helmet_live import LiveSeatbeltChecker
        import numpy as np

        class AlwaysNoBelt:
            def predict_with_metadata(self, crop):
                out = np.zeros((1, 6, 10), np.float32); out[0, 4, 3] = 0.9    # classe 0 = sem cinto
                return [out], {}

        sc = LiveSeatbeltChecker(detector=AlwaysNoBelt(), conf=0.4, every_n=2, min_votes=3, min_box_px=10)
        t = TestLineEventsInLive()
        st = t._run(monkeypatch, tmp_path, label="car", seatbelt_checker=sc)
        assert st["seatbelt_enabled"] is True
        assert st["seatbelt_counts"] == {"com_cinto": 0, "sem_cinto": 1}
        sv = [o for o in t.saved if o.category == "seatbelt_violation"]
        assert len(sv) == 1 and sv[0].source_model == "seatbelt-live" and sv[0].label == "person_without_seatbelt"
