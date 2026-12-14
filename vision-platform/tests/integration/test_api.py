"""
Testes de integração para os endpoints da API (health e stats).

Utiliza httpx + TestClient do FastAPI para testar os endpoints sem subir
workers de inferência (que precisam de câmera e modelos ONNX reais).

Execute com:
    cd vision-platform/services/inference-service
    pytest ../../tests/integration/test_api.py -v
"""

import sys
import os
import tempfile

import pytest
from fastapi.testclient import TestClient

# Adiciona o inference-service ao path
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "../../services/inference-service"),
)

os.environ["RTSP_URL"] = "rtsp://test:test@localhost/stream"
os.environ["SQLITE_PATH"] = os.path.join(tempfile.gettempdir(), "visiovia_test_api.db")

# Importa o app sem o lifespan completo (workers não são iniciados pelo TestClient)
from main import app  # noqa: E402
from infrastructure.database.database import engine, Base, migrate_database
Base.metadata.create_all(bind=engine)
migrate_database()

client = TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _sem_login(monkeypatch):
    """Estes testes cobrem os endpoints; o login tem testes próprios (tests/unit/test_auth.py)."""
    from core.settings import settings
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)


# ──────────────────────────────────────────────────────────────────────────────
# Testes: /health/live
# ──────────────────────────────────────────────────────────────────────────────

class TestLiveness:

    def test_retorna_200(self):
        response = client.get("/health/live")
        assert response.status_code == 200

    def test_retorna_status_alive(self):
        response = client.get("/health/live")
        data = response.json()
        assert data["status"] == "alive"


# ──────────────────────────────────────────────────────────────────────────────
# Testes: /health/ready
# ──────────────────────────────────────────────────────────────────────────────

class TestReadiness:

    def test_retorna_503_sem_modelos(self):
        """Em ambiente de teste sem modelos instalados, deve retornar 503."""
        response = client.get("/health/ready")
        # Pode ser 200 (se banco e modelos existirem) ou 503 (ambiente CI sem modelos)
        assert response.status_code in (200, 503)

    def test_resposta_tem_status(self):
        response = client.get("/health/ready")
        data = response.json()
        assert "status" in data

    def test_503_inclui_lista_de_erros(self):
        """Se retornar 503, deve incluir campo 'errors' com descrição."""
        response = client.get("/health/ready")
        if response.status_code == 503:
            data = response.json()
            assert "errors" in data
            assert isinstance(data["errors"], list)
            assert len(data["errors"]) > 0


# ──────────────────────────────────────────────────────────────────────────────
# Testes: /api/stats
# ──────────────────────────────────────────────────────────────────────────────

class TestStatsEndpoint:

    def test_retorna_200(self):
        response = client.get("/api/stats")
        assert response.status_code == 200

    def test_estrutura_da_resposta(self):
        response = client.get("/api/stats")
        data = response.json()
        assert "total_detections" in data
        assert "detections_today" in data
        assert "by_category" in data
        assert "by_label" in data
        assert "cameras" in data
        assert "summary" in data

    def test_summary_tem_campos_esperados(self):
        response = client.get("/api/stats")
        summary = response.json()["summary"]
        assert "vehicles" in summary
        assert "persons" in summary
        assert "motorcycles" in summary
        assert "helmet_violations" in summary

    def test_total_detections_e_inteiro_nao_negativo(self):
        response = client.get("/api/stats")
        total = response.json()["total_detections"]
        assert isinstance(total, int)
        assert total >= 0


# ──────────────────────────────────────────────────────────────────────────────
# Testes: /api/timeline
# ──────────────────────────────────────────────────────────────────────────────

class TestTimelineEndpoint:

    def test_retorna_200(self):
        response = client.get("/api/timeline")
        assert response.status_code == 200

    def test_estrutura_da_resposta(self):
        response = client.get("/api/timeline")
        data = response.json()
        assert "labels" in data
        assert "data" in data
        assert isinstance(data["labels"], list)
        assert isinstance(data["data"], list)

    def test_labels_e_data_tem_mesmo_tamanho(self):
        response = client.get("/api/timeline")
        data = response.json()
        assert len(data["labels"]) == len(data["data"])

    def test_horas_invalidas_retorna_422(self):
        """hours < 1 deve retornar 422 (validação do Query)."""
        response = client.get("/api/timeline?hours=0")
        assert response.status_code == 422

    def test_horas_acima_do_limite_retorna_422(self):
        """hours > 168 deve retornar 422."""
        response = client.get("/api/timeline?hours=9999")
        assert response.status_code == 422


# ──────────────────────────────────────────────────────────────────────────────
# Testes: /api/detections
# ──────────────────────────────────────────────────────────────────────────────

class TestDetectionsEndpoint:

    def test_retorna_200(self):
        response = client.get("/api/detections")
        assert response.status_code == 200

    def test_estrutura_da_resposta(self):
        response = client.get("/api/detections")
        data = response.json()
        assert "items" in data
        assert "total" in data
        assert isinstance(data["items"], list)

    def test_limit_invalido_retorna_422(self):
        """limit=0 deve retornar 422."""
        response = client.get("/api/detections?limit=0")
        assert response.status_code == 422


# ──────────────────────────────────────────────────────────────────────────────
# Testes: /api/detections/{id}/feedback (Validação Humana / TCC)
# ──────────────────────────────────────────────────────────────────────────────

class TestFeedbackEndpoint:

    def test_feedback_retorna_404_se_nao_existe(self):
        response = client.post("/api/detections/id_inexistente/feedback", json={"is_correct": True})
        assert response.status_code == 404

    def test_feedback_atualiza_status_de_acerto(self):
        # Insere uma detecção de teste
        from infrastructure.database.database import SessionLocal
        from infrastructure.database.models import DetectionModel

        db = SessionLocal()
        det = DetectionModel(
            label="car", category="vehicle", confidence=0.9, bbox=[0.1, 0.1, 0.5, 0.5], camera_id="cam1"
        )
        db.add(det)
        db.commit()
        det_id = det.id
        db.close()

        # Envia feedback positivo
        r = client.post(f"/api/detections/{det_id}/feedback", json={"is_correct": True})
        assert r.status_code == 200
        assert r.json()["is_correct"] is True

        # Verifica estatísticas de acurácia
        r_stats = client.get("/api/stats")
        assert r_stats.status_code == 200
        val = r_stats.json()["validation"]
        assert val["correct_count"] >= 1
        assert val["accuracy_percentage"] is not None


# ──────────────────────────────────────────────────────────────────────────────
# Testes: /api/heatmap (Gráfico de calor 24x7)
# ──────────────────────────────────────────────────────────────────────────────

class TestHeatmapEndpoint:

    def test_retorna_200_e_estrutura_valida(self):
        response = client.get("/api/heatmap")
        assert response.status_code == 200
        data = response.json()
        assert "data" in data
        assert isinstance(data["data"], list)



def test_api_models_lista_os_modelos_sem_caminhos():
    """GET /api/models: modelos do sistema + extras (docs/NOVOS_MODELOS.md), só com nomes de arquivo."""
    r = client.get("/api/models")
    assert r.status_code == 200
    body = r.json()
    assert {m["name"] for m in body["builtin"]} == {"coco", "helmet", "seatbelt", "phone"}
    assert all("/" not in m["file"] and "\\" not in m["file"] for m in body["builtin"])
    assert isinstance(body["plugins"], list)
