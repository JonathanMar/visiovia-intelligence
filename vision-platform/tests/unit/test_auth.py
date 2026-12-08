"""Login: senhas, sessões, papéis, bloqueio, CSRF, auditoria e autoria da validação."""

import os
import sys
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

import main  # noqa: E402
import api.stats as stats_api  # noqa: E402
from core import security  # noqa: E402
from core.settings import settings  # noqa: E402
from infrastructure.database import database  # noqa: E402
from infrastructure.database.models import (  # noqa: E402
    AuditLogModel, AuthSessionModel, DetectionModel, UserModel,
)

ADMIN_PW = "Painel#2026"


@pytest.fixture
def db_factory(monkeypatch, tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'auth.db'}", connect_args={"check_same_thread": False})
    database.Base.metadata.create_all(bind=eng)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    monkeypatch.setattr(database, "SessionLocal", factory)
    monkeypatch.setattr(stats_api, "SessionLocal", factory)
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "AUTH_MAX_FAILED", 3)
    import api.auth as auth_api
    auth_api._ip_fails.clear()
    from infrastructure import auth_service as _svc
    _svc._fail_counts.clear(); _svc._locked.clear()
    return factory


def new_client():
    return TestClient(main.app, raise_server_exceptions=True)   # sem "with": não roda o lifespan


@pytest.fixture
def admin(db_factory):
    c = new_client()
    r = c.post("/api/auth/setup", json={"username": "Admin", "full_name": "Adm", "password": ADMIN_PW})
    assert r.status_code == 200, r.text
    return c


def make_user(admin_client, username, role):
    """Cria o usuário, entra com a senha provisória e define a definitiva. Devolve o cliente logado."""
    r = admin_client.post("/api/auth/users", json={"username": username, "role": role})
    assert r.status_code == 200, r.text
    temp = r.json()["temporary_password"]
    c = new_client()
    assert c.post("/api/auth/login", json={"username": username, "password": temp}).status_code == 200
    assert c.get("/api/stats").json()["code"] == "must_change_password"
    final = "Outra#Senha77"
    r = c.post("/api/auth/password", json={"current_password": temp, "new_password": final})
    assert r.status_code == 200, r.text
    return c


class TestSecurity:
    def test_hash_e_verificacao(self):
        h = security.hash_password("uma frase longa")
        assert h.startswith("scrypt$") and "uma frase" not in h
        assert security.verify_password("uma frase longa", h)
        assert not security.verify_password("outra", h)
        assert not security.verify_password("x", "lixo")
        assert security.hash_password("a") != security.hash_password("a")   # sal

    def test_regras_de_senha(self):
        assert security.password_problems("curta")
        assert security.password_problems("Maria.Silva#2026", "maria.silva")
        assert security.password_problems("aaaaaaaaaaaa")
        assert security.password_problems("semmaiuscula1!")
        assert security.password_problems("SEMMINUSCULA1!")
        assert security.password_problems("SemNumero!!")
        assert security.password_problems("SemSimbolo12")
        assert security.password_problems("Correto#Cavalo9") == []
        assert security.password_problems("Senha@123")          # composição ok, mas senha comum
        assert security.password_problems("Password1!")


class TestAcesso:
    def test_sem_login(self, db_factory):
        c = new_client()
        assert c.get("/health/live").status_code == 200
        assert c.get("/login").status_code == 200
        r = c.get("/api/stats")
        assert r.status_code == 401 and r.json()["code"] == "not_authenticated"
        r = c.get("/", follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/login"
        r = c.get("/docs", follow_redirects=False)
        assert r.status_code == 401
        assert c.get("/api/auth/status").json()["needs_setup"] is True

    def test_setup_unico(self, admin):
        st = admin.get("/api/auth/status").json()
        assert st["needs_setup"] is False
        r = new_client().post("/api/auth/setup", json={"username": "outro", "password": "Qualquer#Coisa1"})
        assert r.status_code == 409
        me = admin.get("/api/auth/me").json()
        assert (me["username"], me["role"]) == ("admin", "admin")   # nome normalizado

    def test_cookie_seguro_e_token_so_em_hash(self, admin, db_factory):
        cookie = next(c for c in admin.cookies.jar if c.name == settings.AUTH_COOKIE_NAME)
        assert cookie.has_nonstandard_attr("HttpOnly")
        db = db_factory()
        hashes = [s.token_hash for s in db.query(AuthSessionModel)]
        db.close()
        assert cookie.value not in hashes and security.token_hash(cookie.value) in hashes

    def test_logout_encerra_a_sessao(self, admin):
        token = admin.cookies.get(settings.AUTH_COOKIE_NAME)
        assert admin.post("/api/auth/logout").status_code == 200
        c = new_client()
        c.cookies.set(settings.AUTH_COOKIE_NAME, token)
        assert c.get("/api/stats").status_code == 401

    def test_sessao_ociosa_expira(self, admin, db_factory):
        db = db_factory()
        s = db.query(AuthSessionModel).first()
        s.last_seen_at = s.last_seen_at - timedelta(minutes=settings.AUTH_IDLE_MINUTES + 1)
        db.commit()
        db.close()
        assert admin.get("/api/auth/me").status_code == 401


class TestLogin:
    def test_mensagem_igual_para_usuario_inexistente(self, admin):
        c = new_client()
        a = c.post("/api/auth/login", json={"username": "ninguem", "password": "x" * 12})
        b = c.post("/api/auth/login", json={"username": "admin", "password": "errada-errada"})
        assert a.status_code == b.status_code == 401
        assert a.json()["detail"] == b.json()["detail"]

    def test_bloqueio_apos_tentativas(self, admin):
        c = new_client()
        for _ in range(settings.AUTH_MAX_FAILED):
            c.post("/api/auth/login", json={"username": "admin", "password": "errada-errada"})
        r = c.post("/api/auth/login", json={"username": "admin", "password": ADMIN_PW})
        assert r.status_code == 401   # bloqueada mesmo com a senha certa, sem revelar que a conta existe
        assert r.json()["code"] == "invalid_credentials"
        users = admin.get("/api/auth/users").json()["users"]
        uid = next(u["id"] for u in users if u["username"] == "admin")
        assert admin.patch(f"/api/auth/users/{uid}", json={"unlock": True}).status_code == 200
        assert c.post("/api/auth/login", json={"username": "admin", "password": ADMIN_PW}).status_code == 200

    def test_csrf_origem_externa(self, admin):
        r = admin.post("/api/live/stop", headers={"Origin": "https://malicioso.example"})
        assert r.status_code == 403 and r.json()["code"] == "bad_origin"
        assert admin.post("/api/live/stop", headers={"Origin": "http://testserver"}).status_code == 200


class TestPapeis:
    def test_leitor_so_consulta(self, admin):
        c = make_user(admin, "leitor1", "leitor")
        assert c.get("/api/stats").status_code == 200
        r = c.post("/api/live/stop")
        assert r.status_code == 403 and "leitor" in r.json()["detail"]
        assert c.get("/api/auth/users").status_code == 403
        # pode trocar a própria senha e sair
        assert c.post("/api/auth/logout").status_code == 200

    def test_operador_opera_mas_nao_apaga_nem_administra(self, admin):
        c = make_user(admin, "oper1", "operador")
        assert c.post("/api/live/stop").status_code == 200
        assert c.post("/api/reset").status_code == 403
        assert admin.post("/api/reset").status_code == 200   # rota existe; só o admin apaga
        assert c.get("/api/auth/audit").status_code == 403
        assert c.post("/api/auth/users", json={"username": "x1x", "role": "admin"}).status_code == 403

    def test_ultimo_admin_protegido(self, admin):
        uid = admin.get("/api/auth/me").json()["id"]
        assert admin.patch(f"/api/auth/users/{uid}", json={"role": "leitor"}).status_code == 400
        assert admin.patch(f"/api/auth/users/{uid}", json={"is_active": False}).status_code == 400

    def test_desativar_e_redefinir_encerram_sessoes(self, admin):
        c = make_user(admin, "oper2", "operador")
        uid = next(u["id"] for u in admin.get("/api/auth/users").json()["users"] if u["username"] == "oper2")
        r = admin.patch(f"/api/auth/users/{uid}", json={"reset_password": True})
        assert r.json()["temporary_password"] and r.json()["user"]["must_change_password"]
        assert c.get("/api/stats").status_code == 401
        admin.patch(f"/api/auth/users/{uid}", json={"is_active": False})
        c2 = new_client()
        r = c2.post("/api/auth/login", json={"username": "oper2", "password": r.json()["temporary_password"]})
        assert r.status_code == 403

    def test_mudar_papel_encerra_sessoes(self, admin):
        c = make_user(admin, "oper3", "operador")
        uid = next(u["id"] for u in admin.get("/api/auth/users").json()["users"] if u["username"] == "oper3")
        admin.patch(f"/api/auth/users/{uid}", json={"role": "leitor"})
        assert c.get("/api/stats").status_code == 401

    def test_usuario_invalido_e_duplicado(self, admin):
        assert admin.post("/api/auth/users", json={"username": "A B", "role": "leitor"}).status_code == 400
        assert admin.post("/api/auth/users", json={"username": "admin", "role": "leitor"}).status_code == 409
        assert admin.post("/api/auth/users", json={"username": "zzz", "role": "dono"}).status_code == 400


class TestAuditoriaEValidacao:
    def test_validacao_registra_autor(self, admin, db_factory):
        db = db_factory()
        db.add(DetectionModel(id="d1", label="BikesNoHelmets", category="helmet_violation", confidence=0.9,
                              bbox=[0, 0, 1, 1], camera_id="cam"))
        db.commit()
        db.close()
        c = make_user(admin, "aval1", "operador")
        r = c.post("/api/detections/d1/feedback", json={"is_correct": True})
        assert r.status_code == 200, r.text
        db = db_factory()
        det = db.get(DetectionModel, "d1")
        assert det.validated_by == "aval1" and det.validated_at is not None
        acts = [(a.username, a.action) for a in db.query(AuditLogModel)]
        db.close()
        assert ("aval1", "validation") in acts
        events = admin.get("/api/auth/audit?username=aval1").json()["events"]
        assert {"login", "password_changed", "validation"} <= {e["action"] for e in events}

    def test_falhas_de_login_auditadas(self, admin, db_factory):
        new_client().post("/api/auth/login", json={"username": "admin", "password": "errada-errada"})
        events = admin.get("/api/auth/audit?action=login_failed").json()["events"]
        assert events and events[0]["username"] == "admin"


def test_login_desativado(monkeypatch, db_factory):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    c = new_client()
    assert c.get("/api/auth/me").json()["auth_enabled"] is False
    assert c.get("/", follow_redirects=False).status_code == 200


def test_senha_nao_aparece_no_banco(admin, db_factory):
    db = db_factory()
    u = db.query(UserModel).first()
    db.close()
    assert ADMIN_PW not in u.password_hash


class TestAtrasDeTunel:
    """Backend exposto por Tailscale Funnel / Vercel: o túnel conecta a partir de 127.0.0.1."""

    @pytest.mark.parametrize("hdr", [{"x-forwarded-for": "203.0.113.9"},
                                     {"tailscale-funnel-request": "?1"},
                                     {"x-vercel-id": "gru1::abc"}])
    def test_setup_recusado_pelo_tunel(self, db_factory, hdr):
        r = new_client().post("/api/auth/setup", headers=hdr,
                              json={"username": "intruso", "password": "Outra#Longa99"})
        assert r.status_code == 403 and r.json()["code"] == "setup_remote"

    def test_origem_do_frontend_na_vercel(self, admin, monkeypatch):
        origin = {"origin": "https://visiovia.vercel.app"}
        assert admin.post("/api/live/stop", headers=origin).status_code == 403
        monkeypatch.setattr(settings, "AUTH_ALLOWED_ORIGINS", "https://visiovia.vercel.app/")
        assert admin.post("/api/live/stop", headers=origin).status_code != 403
        # proxy que repassa o host original também é aceito
        monkeypatch.setattr(settings, "AUTH_ALLOWED_ORIGINS", "")
        r = admin.post("/api/live/stop", headers={**origin, "x-forwarded-host": "visiovia.vercel.app"})
        assert r.status_code != 403

    def test_ip_do_cabecalho_so_com_segredo_do_proxy(self, admin, monkeypatch):
        import api.auth as auth_api
        hdr = {"x-vercel-forwarded-for": "198.51.100.7"}
        admin.post("/api/auth/login", headers=hdr, json={"username": "ninguem", "password": "errada errada"})
        assert "198.51.100.7" not in auth_api._ip_fails        # cabeçalho forjado é ignorado
        monkeypatch.setattr(settings, "PROXY_SECRET", "s3gredo-do-proxy")
        admin.post("/api/auth/login", headers={**hdr, "x-proxy-secret": "errado"},
                   json={"username": "ninguem", "password": "errada errada"})
        assert "198.51.100.7" not in auth_api._ip_fails
        for _ in range(auth_api._IP_MAX_FAILS):
            admin.post("/api/auth/login", headers={**hdr, "x-proxy-secret": "s3gredo-do-proxy"},
                       json={"username": "ninguem", "password": "errada errada"})
        assert auth_api._ip_blocked("198.51.100.7")

    def test_bloqueio_vale_so_para_o_endereco_do_atacante(self, admin, monkeypatch):
        monkeypatch.setattr(settings, "PROXY_SECRET", "s3gredo-do-proxy")
        atacante = {"x-vercel-forwarded-for": "203.0.113.66", "x-proxy-secret": "s3gredo-do-proxy"}
        c = new_client()
        for _ in range(settings.AUTH_MAX_FAILED + 1):
            assert c.post("/api/auth/login", headers=atacante,
                          json={"username": "admin", "password": "errada-errada"}).status_code == 401
        assert c.post("/api/auth/login", headers=atacante,
                      json={"username": "admin", "password": ADMIN_PW}).status_code == 401
        # o dono, de outro endereço, continua entrando
        assert new_client().post("/api/auth/login", json={"username": "admin", "password": ADMIN_PW}).status_code == 200


class TestEndurecimento:
    """Achados da auditoria: XSS armazenado, caminho de arquivo, pasta do lote, cabeçalhos."""

    def _det(self, db_factory):
        db = db_factory()
        d = DetectionModel(label="car", category="vehicle", confidence=0.9, bbox=[0.1, 0.1, 0.2, 0.2],
                           camera_id="cam", source_model="coco")
        db.add(d); db.commit(); i = d.id; db.close()
        return i

    @pytest.mark.parametrize("campo,valor", [
        ("corrected_category", "/tmp/FORA_DO_REPO"),
        ("corrected_category", "../../../../x"),
        ("corrected_label", "<img src=x onerror=alert(1)>"),
        ("notes", "<script>alert(1)</script>"),
    ])
    def test_feedback_recusa_marcacao_e_caminhos(self, admin, db_factory, campo, valor):
        i = self._det(db_factory)
        r = admin.post(f"/api/detections/{i}/feedback", json={"is_correct": False, campo: valor})
        assert r.status_code == 422

    def test_exportacao_presa_a_pasta_base(self, tmp_path, monkeypatch):
        import api.stats as st
        from types import SimpleNamespace
        monkeypatch.setattr(st, "settings", SimpleNamespace(_REPO_ROOT=str(tmp_path)))
        class D: category = "a/../../../fora"; label = "x"; frame_path = None
        req = st.FeedbackRequest(is_correct=True, corrected_category="/abs/../../fora")
        st._export_validation_sample(D(), req)
        base = tmp_path / "models_local" / "validation"
        assert sorted(p.name for p in base.iterdir()) == ["abs_fora"]          # virou um nome simples
        assert sorted(p.name for p in tmp_path.iterdir()) == ["models_local"]  # nada fora da base

    def test_upload_recusa_camera_id_com_html(self, admin):
        r = admin.post("/api/upload/image", data={"camera_id": "<svg onload=alert(1)>"},
                       files={"file": ("a.jpg", b"x", "image/jpeg")})
        assert r.status_code == 422

    def test_lote_so_em_pastas_permitidas(self, admin):
        r = admin.post("/api/batch/start", json={"folder": "/etc"})
        assert r.status_code == 404 and "/etc" not in r.text
        r = admin.post("/api/batch/start", json={"folder": "~/Pictures"})
        assert r.status_code == 404

    def test_cabecalhos_de_seguranca(self, admin):
        for url in ("/login", "/api/auth/status", "/api/stats"):
            h = admin.get(url).headers
            assert h["x-frame-options"] == "DENY" and h["x-content-type-options"] == "nosniff"
            assert "frame-ancestors 'none'" in h["content-security-policy"]
            assert "no-store" in h["cache-control"]
        assert "strict-transport-security" in admin.get("/login", headers={"x-forwarded-proto": "https"}).headers
        assert new_client().get("/api/stats").headers["x-frame-options"] == "DENY"   # também no 401

    def test_origin_null_recusado(self, admin):
        assert admin.post("/api/live/stop", headers={"Origin": "null"}).status_code == 403

    def test_healthz_nao_e_publico(self, db_factory):
        assert new_client().get("/healthz", follow_redirects=False).status_code in (401, 303)

    def test_troca_de_senha_conta_no_limite_por_ip(self, admin):
        import api.auth as auth_api
        for _ in range(auth_api._IP_MAX_FAILS):
            admin.post("/api/auth/password", json={"current_password": "errada errada", "new_password": "Nova#Senha2026"})
        r = admin.post("/api/auth/password", json={"current_password": ADMIN_PW, "new_password": "Nova#Senha2026"})
        assert r.status_code == 429


class TestSenhaProvisoria:
    def test_curta_e_facil_de_digitar(self, admin):
        import api.auth as auth_api
        r = admin.post("/api/auth/users", json={"username": "op1", "role": "operador"})
        temp = r.json()["temporary_password"]
        assert len(temp) == 8 and set(temp) <= set(auth_api.TEMP_ALPHABET)
        c = new_client()
        assert c.post("/api/auth/login", json={"username": "op1", "password": temp}).status_code == 200
        # a senha definitiva continua exigindo a política completa
        r = c.post("/api/auth/password", json={"current_password": temp, "new_password": "curta1"})
        assert r.status_code == 400

    def test_vence_depois_do_prazo(self, admin, db_factory):
        temp = admin.post("/api/auth/users", json={"username": "op2", "role": "leitor"}).json()["temporary_password"]
        db = db_factory()
        u = db.query(UserModel).filter_by(username="op2").one()
        u.password_changed_at -= timedelta(hours=settings.AUTH_TEMP_PASSWORD_HOURS + 1)
        db.commit(); db.close()
        r = new_client().post("/api/auth/login", json={"username": "op2", "password": temp})
        assert r.status_code == 401 and r.json()["code"] == "temp_expired"
