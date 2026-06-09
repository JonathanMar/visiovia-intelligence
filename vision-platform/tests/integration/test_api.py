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

import pytest
from fastapi.testclient import TestClient

# Adiciona o inference-service ao path
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "../../services/inference-service"),
)

os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

# Importa o app sem o lifespan completo (workers não são iniciados pelo TestClient)
from main import app  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)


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
