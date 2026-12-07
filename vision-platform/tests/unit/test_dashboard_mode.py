"""
Testes do modo dashboard-only:
  - ENABLE_BACKGROUND_PIPELINE=false → lifespan não cria nenhum processo de worker
  - ALLOW_SYNTHETIC_DEMO=false       → demo_synthetic some da lista e /api/live/start retorna 403

Nenhum worker real é iniciado: mp.Process é substituído por mock e o banco é isolado.
"""

import os
import sys
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

import main  # noqa: E402
import api.live as live  # noqa: E402
from core.settings import settings  # noqa: E402


@pytest.fixture(autouse=True)
def _sem_login(monkeypatch):
    """Estes testes cobrem o modo dashboard; o login tem testes próprios (test_auth.py)."""
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)


@pytest.fixture
def isolated_lifespan(monkeypatch, tmp_path):
    """Neutraliza banco e diretório de frames; substitui mp.Process por mock."""
    monkeypatch.setattr(main.Base.metadata, "create_all", lambda **kw: None)
    monkeypatch.setattr(main, "enable_sqlite_wal", lambda: None)
    monkeypatch.setattr(main, "migrate_database", lambda: None)
    monkeypatch.setattr(settings, "FRAMES_DIR", str(tmp_path / "frames"))

    proc = MagicMock()
    proc.is_alive.return_value = False
    process_cls = MagicMock(return_value=proc)
    monkeypatch.setattr(main.mp, "Process", process_cls)
    return process_cls, proc


class TestBackgroundPipeline:

    def test_desabilitado_nao_cria_workers(self, monkeypatch, isolated_lifespan):
        process_cls, _ = isolated_lifespan
        monkeypatch.setattr(settings, "ENABLE_BACKGROUND_PIPELINE", False)

        with TestClient(main.app) as client:
            assert client.get("/health/live").status_code == 200

        process_cls.assert_not_called()

    def test_habilitado_preserva_cinco_workers(self, monkeypatch, isolated_lifespan):
        process_cls, proc = isolated_lifespan
        monkeypatch.setattr(settings, "ENABLE_BACKGROUND_PIPELINE", True)

        with TestClient(main.app):
            pass

        names = [c.kwargs["name"] for c in process_cls.call_args_list]
        assert names == ["capture", "primary", "helmet", "seatbelt", "persistence"]
        assert proc.start.call_count == 5
        assert proc.terminate.call_count == 5


class TestSyntheticDemo:

    @pytest.fixture
    def client(self):
        # Sem `with`: o lifespan (e os workers) não roda.
        return TestClient(main.app)

    @pytest.fixture(autouse=True)
    def no_live_thread(self, monkeypatch):
        """Garante que nenhum loop de câmera real seja iniciado pelos testes."""
        started = []
        monkeypatch.setattr(live.threading, "Thread", lambda **kw: MagicMock(start=lambda: started.append(kw)))
        monkeypatch.setitem(live._live_state, "running", False)
        return started

    def test_desabilitado_oculta_camera_sintetica(self, monkeypatch, client):
        monkeypatch.setattr(settings, "ALLOW_SYNTHETIC_DEMO", False)
        ids = [c["id"] for c in client.get("/api/live/cameras").json()["cameras"]]
        assert "demo_synthetic" not in ids
        assert ids, "câmeras reais devem continuar listadas"

    def test_desabilitado_start_sintetico_retorna_403(self, monkeypatch, client, no_live_thread):
        monkeypatch.setattr(settings, "ALLOW_SYNTHETIC_DEMO", False)
        r = client.post("/api/live/start?camera_id=demo_synthetic")
        assert r.status_code == 403
        assert no_live_thread == []
        assert live._live_state["running"] is False

    def test_desabilitado_default_do_start_tambem_bloqueia(self, monkeypatch, client):
        """O parâmetro padrão de /start é demo_synthetic; deve ser bloqueado também."""
        monkeypatch.setattr(settings, "ALLOW_SYNTHETIC_DEMO", False)
        assert client.post("/api/live/start").status_code == 403

    def test_desabilitado_nao_afeta_camera_real(self, monkeypatch, client, no_live_thread):
        monkeypatch.setattr(settings, "ALLOW_SYNTHETIC_DEMO", False)
        real_id = next(k for k, v in live.PUBLIC_CAMERAS.items() if v["url"] != "synthetic")
        r = client.post(f"/api/live/start?camera_id={real_id}")
        assert r.status_code == 200
        assert len(no_live_thread) == 1

    def test_habilitado_preserva_comportamento_legado(self, monkeypatch, client, no_live_thread):
        monkeypatch.setattr(settings, "ALLOW_SYNTHETIC_DEMO", True)
        ids = [c["id"] for c in client.get("/api/live/cameras").json()["cameras"]]
        assert "demo_synthetic" in ids
        assert client.post("/api/live/start?camera_id=demo_synthetic").status_code == 200
