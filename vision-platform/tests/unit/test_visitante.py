"""Acesso de teste: cadastro aberto, link /demo, papel visitante e teste de imagens sem gravar."""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_auth import ADMIN_PW, admin, db_factory, new_client  # noqa: E402,F401

import api.auth as auth_api  # noqa: E402
import api.demo as demo_api  # noqa: E402
import api.live as live  # noqa: E402
import api.upload as upload_api  # noqa: E402
from core.settings import settings  # noqa: E402
from infrastructure.database.models import AuditLogModel, AuthSessionModel, DetectionModel, UserModel  # noqa: E402

SENHA = "Visita#Forte42"


@pytest.fixture(autouse=True)
def _limpa_limites(monkeypatch):
    auth_api._signups.clear()
    demo_api._recent.clear()
    demo_api._demo_logins.clear()
    monkeypatch.setattr(settings, "AUTH_SIGNUP_ENABLED", True)
    monkeypatch.setattr(settings, "DEMO_ENABLED", True)
    monkeypatch.setitem(live._live_state, "running", False)
    monkeypatch.setitem(live._live_state, "camera_id", None)
    monkeypatch.setitem(live._live_state, "started_by_role", None)
    monkeypatch.setitem(live._live_state, "thread", None)


def visitante(username="maria"):
    c = new_client()
    r = c.post("/api/auth/register", json={"username": username, "full_name": "Maria", "password": SENHA})
    assert r.status_code == 200, r.text
    return c


def demo():
    c = new_client()
    r = c.get("/demo", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/teste", r.text
    return c


# ── Cadastro ─────────────────────────────────────────────────────────────────

def test_cadastro_cria_visitante_logado(admin, db_factory):
    c = visitante()
    me = c.get("/api/auth/me").json()
    assert me["role"] == "visitante" and me["username"] == "maria"
    db = db_factory()
    assert db.query(AuditLogModel).filter_by(action="user_registered", username="maria").count() == 1


def test_cadastro_segue_a_politica_de_senha(admin):
    c = new_client()
    r = c.post("/api/auth/register", json={"username": "joao", "password": "Senha@123"})
    assert r.status_code == 400 and r.json()["code"] == "weak_password"
    r = c.post("/api/auth/register", json={"username": "joao", "password": "Joao#Forte42"})
    assert r.status_code == 400   # nome de usuário dentro da senha


def test_cadastro_nao_escolhe_papel_nem_repete_nome(admin):
    c = new_client()
    r = c.post("/api/auth/register", json={"username": "admin", "password": SENHA})
    assert r.status_code == 409
    r = c.post("/api/auth/register", json={"username": "visitante", "password": SENHA})
    assert r.status_code == 409   # nome reservado à conta de demonstração
    r = c.post("/api/auth/register", json={"username": "ana", "password": SENHA, "role": "admin"})
    assert r.status_code == 200 and r.json()["user"]["role"] == "visitante"


def test_cadastro_desligado_e_antes_do_admin(db_factory, monkeypatch):
    c = new_client()
    assert c.post("/api/auth/register", json={"username": "ana", "password": SENHA}).status_code == 409
    monkeypatch.setattr(settings, "AUTH_SIGNUP_ENABLED", False)
    assert c.get("/api/auth/status").json()["signup_enabled"] is False
    assert c.post("/api/auth/register", json={"username": "ana", "password": SENHA}).status_code == 403


def test_cadastro_limitado_por_endereco(admin):
    for i in range(auth_api._SIGNUP_PER_IP):
        visitante(f"pessoa{i}")
    r = new_client().post("/api/auth/register", json={"username": "maisuma", "password": SENHA})
    assert r.status_code == 429


def test_admin_promove_visitante(admin, db_factory):
    visitante()
    uid = db_factory().query(UserModel).filter_by(username="maria").one().id
    assert admin.patch(f"/api/auth/users/{uid}", json={"role": "operador"}).status_code == 200
    c = new_client()
    c.post("/api/auth/login", json={"username": "maria", "password": SENHA})
    assert c.get("/api/stats").status_code == 200


# ── Link /demo ───────────────────────────────────────────────────────────────

def test_link_demo_entra_direto(admin, db_factory):
    c = demo()
    info = c.get("/api/demo/info").json()
    assert info["user"]["shared"] is True and info["user"]["role"] == "visitante"
    assert len(info["samples"]) == 11 and {s["kind"] for s in info["samples"]} == {"capacete", "cinto", "outras"}
    for s in info["samples"]:
        assert c.get(s["url"]).status_code == 200
    db = db_factory()
    u = db.query(UserModel).filter_by(username="visitante").one()
    # sessão curta, e já logado não cria outra
    n = db.query(AuthSessionModel).filter_by(user_id=u.id).count()
    assert c.get("/demo", follow_redirects=False).headers["location"] == "/teste"
    assert db.query(AuthSessionModel).filter_by(user_id=u.id).count() == n == 1


def test_visitante_ve_simulacao_de_animal(admin):
    c = demo()
    r = c.get("/api/demo/animal-sim?cena=abandono")
    assert r.status_code == 200 and r.json()["eventos"][0]["categoria"] == "animal_abandoned_violation"
    assert c.get("/api/demo/animal-sim?cena=tutor").json()["eventos"] == []
    assert c.get("/api/demo/animal-sim?cena=../etc").status_code == 404
    assert new_client().get("/api/demo/animal-sim").status_code == 401


def test_link_demo_sem_senha_e_sem_login_pelo_formulario(admin):
    c = demo()
    r = c.post("/api/auth/password", json={"current_password": "x", "new_password": SENHA})
    assert r.status_code == 403


def test_link_demo_desligado_ou_conta_desativada(admin, db_factory, monkeypatch):
    demo()
    uid = db_factory().query(UserModel).filter_by(username="visitante").one().id
    assert admin.patch(f"/api/auth/users/{uid}", json={"is_active": False}).status_code == 200
    r = new_client().get("/demo", follow_redirects=False)
    assert r.headers["location"] == "/login?demo=off"
    monkeypatch.setattr(settings, "DEMO_ENABLED", False)
    r = new_client().get("/demo", follow_redirects=False)
    assert r.headers["location"] == "/login?demo=off"


def test_link_demo_nao_reaproveita_conta_de_verdade(admin):
    # se "visitante" for o nome de uma conta da equipe, o link não entra nela
    assert admin.post("/api/auth/users", json={"username": "visitante", "role": "operador"}).status_code == 200
    r = new_client().get("/demo", follow_redirects=False)
    assert r.headers["location"] == "/login?demo=off"


def test_link_demo_limita_sessoes(admin, db_factory, monkeypatch):
    from infrastructure import auth_service as svc
    monkeypatch.setattr(svc, "MAX_DEMO_SESSIONS", 3)
    monkeypatch.setattr(svc.trim_sessions, "__defaults__", (3,))
    for _ in range(5):
        demo()
    db = db_factory()
    uid = db.query(UserModel).filter_by(username="visitante").one().id
    assert db.query(AuthSessionModel).filter_by(user_id=uid).count() == 3


# ── O que o visitante vê ─────────────────────────────────────────────────────

@pytest.mark.parametrize("entrar", [visitante, demo], ids=["cadastro", "link"])
def test_visitante_nao_ve_dados_nem_videos(admin, entrar):
    c = entrar()
    for url in ("/api/stats", "/api/detections", "/api/frames/qualquer", "/api/validation/report",
                "/api/campus/locations", "/api/campus/hotspots", "/api/upload/status", "/api/auth/users",
                "/api/live/zones", "/openapi.json", "/docs"):
        assert c.get(url).status_code == 403, url
    for url in ("/api/upload/video", "/api/upload/image", "/api/live/zones", "/api/live/line",
                "/api/detections/x/feedback", "/api/reset"):
        assert c.post(url).status_code == 403, url
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/teste"
    assert c.get("/teste").status_code == 200


def test_lista_de_cameras_sem_videos_gravados(admin, monkeypatch, tmp_path):
    (tmp_path / "IMG_campus.mov").write_bytes(b"x")
    monkeypatch.setattr(settings, "VIDEOS_DIR", str(tmp_path))
    ids_admin = {c["id"] for c in admin.get("/api/live/cameras").json()["cameras"]}
    assert "video:IMG_campus.mov" in ids_admin
    c = visitante()
    cams = c.get("/api/live/cameras").json()["cameras"]
    assert cams and all(not x["id"].startswith("video:") for x in cams)
    assert "IMG_campus" not in str(cams)
    r = c.post("/api/live/start", params={"camera_id": "video:IMG_campus.mov"})
    assert r.status_code == 404


def test_status_e_stream_escondem_video_da_equipe(admin, monkeypatch):
    monkeypatch.setitem(live._live_state, "running", True)
    monkeypatch.setitem(live._live_state, "camera_id", "video:IMG_campus.mov")
    monkeypatch.setitem(live._live_state, "camera_label", "Vídeo gravado: IMG_campus.mov")
    monkeypatch.setitem(live._live_state, "last_frame_b64", "QUFB")
    monkeypatch.setitem(live._live_state, "started_by_role", "admin")
    c = visitante()
    st = c.get("/api/live/status").json()
    assert st == {"running": False, "busy": True, "camera_id": None, "camera_label": None}
    body = c.get("/api/live/stream").text
    assert "busy" in body and "QUFB" not in body and "IMG_campus" not in body
    # não para nem troca a câmera da equipe
    assert c.post("/api/live/stop").status_code == 403
    r = c.post("/api/live/start", params={"camera_id": "br101_itajai"})
    assert r.status_code == 409 and r.json()["code"] == "busy"
    assert admin.get("/api/live/status").json()["camera_id"] == "video:IMG_campus.mov"


def test_camera_publica_aberta_pela_equipe_nao_fecha(admin, monkeypatch):
    monkeypatch.setitem(live._live_state, "running", True)
    monkeypatch.setitem(live._live_state, "camera_id", "br101_itajai")
    monkeypatch.setitem(live._live_state, "started_by_role", "operador")
    c = visitante()
    assert c.get("/api/live/status").json()["camera_id"] == "br101_itajai"   # pode assistir
    assert c.post("/api/live/stop").status_code == 403


def test_visitante_abre_camera_publica_sem_gravar(admin, monkeypatch):
    iniciadas = []

    class FakeThread:
        def __init__(self, target=None, args=(), **kw):
            iniciadas.append(args)

        def start(self):
            pass

        def is_alive(self):
            return False

    monkeypatch.setattr(live.threading, "Thread", FakeThread)
    c = visitante()
    r = c.post("/api/live/start", params={"camera_id": "br101_itajai"})
    assert r.status_code == 200, r.text
    assert live._live_state["persist"] is False and live._live_state["started_by_role"] == "visitante"
    assert c.post("/api/live/stop").json()["status"] == "stopped"
    # a equipe grava normalmente
    monkeypatch.setitem(live._live_state, "running", False)
    assert admin.post("/api/live/start", params={"camera_id": "br101_itajai"}).status_code == 200
    assert live._live_state["persist"] is True
    live._live_state["running"] = False


# ── Teste de imagens ─────────────────────────────────────────────────────────

class FakeDetector:
    def detect(self, frame):
        return [{"label": "motorcycle", "category": "motorcycle", "confidence": 0.9, "bbox": [1, 1, 20, 20],
                 "source_model": "coco"}]


@pytest.fixture
def detector_falso(monkeypatch, tmp_path):
    monkeypatch.setattr(upload_api, "_get_coco_detector", lambda: FakeDetector())
    monkeypatch.setattr(upload_api, "analyze_image", lambda frame, dets: (
        [{"label": "BikesNoHelmets", "category": "helmet_violation", "confidence": 0.8, "bbox": [2, 2, 9, 9],
          "source_model": "helmet"}], {"helmet": True}))
    monkeypatch.setattr(settings, "FRAMES_DIR", str(tmp_path / "frames"))
    return tmp_path / "frames"


def _jpg(w=64, h=48):
    ok, buf = cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))
    return buf.tobytes()


def test_exemplo_detecta_sem_gravar(admin, db_factory, detector_falso):
    c = demo()
    r = c.post("/api/demo/detect", data={"sample": "moto-sem-capacete-1"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["summary"] == {"moto": 1, "sem capacete": 1}
    assert d["preview"].startswith("data:image/jpeg;base64,")
    assert db_factory().query(DetectionModel).count() == 0
    assert not detector_falso.exists() or not any(detector_falso.rglob("*"))


def test_foto_enviada_detecta_sem_gravar(admin, db_factory, detector_falso):
    c = visitante()
    r = c.post("/api/demo/detect", files={"file": ("foto.jpg", _jpg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    assert db_factory().query(DetectionModel).count() == 0


def test_teste_de_imagem_recusa_entradas_ruins(admin, detector_falso):
    c = visitante()
    assert c.post("/api/demo/detect", data={"sample": "../../main.py"}).status_code == 400
    assert c.post("/api/demo/detect").status_code == 400
    assert c.post("/api/demo/detect", files={"file": ("x.jpg", b"nao e imagem", "image/jpeg")}).status_code == 400
    # PNG com cabeçalho de 100 000 x 100 000: recusado sem decodificar
    bomba = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (100000).to_bytes(4, "big") * 2 + b"\x08\x02\x00\x00\x00"
    assert c.post("/api/demo/detect", files={"file": ("b.png", bomba, "image/png")}).status_code == 400
    grande = _jpg() + b"\x00" * (demo_api.MAX_IMAGE_BYTES + 1)
    assert c.post("/api/demo/detect", files={"file": ("g.jpg", grande, "image/jpeg")}).status_code == 413


def test_teste_de_imagem_tem_limite_por_minuto(admin, detector_falso, monkeypatch):
    monkeypatch.setattr(demo_api, "_RATE_MAX", 2)
    c = visitante()
    for _ in range(2):
        assert c.post("/api/demo/detect", data={"sample": "carro-sem-cinto-1"}).status_code == 200
    assert c.post("/api/demo/detect", data={"sample": "carro-sem-cinto-1"}).status_code == 429


def test_tamanho_lido_do_cabecalho():
    assert demo_api.image_size(_jpg(64, 48)) == (64, 48)
    ok, png = cv2.imencode(".png", np.zeros((30, 70, 3), np.uint8))
    assert demo_api.image_size(png.tobytes()) == (70, 30)
    assert demo_api.image_size(b"GIF89a....") is None


def test_exemplos_existem_e_tem_creditos():
    for i, _, _ in demo_api.SAMPLES:
        assert (demo_api.DEMO_DIR / f"{i}.jpg").is_file()
    creditos = (demo_api.DEMO_DIR / "CREDITOS.md").read_text(encoding="utf-8")
    assert "CC BY 4.0" in creditos and "roboflow.com" in creditos


def test_equipe_tambem_abre_a_pagina_de_teste(admin):
    assert admin.get("/teste").status_code == 200
    assert admin.get("/api/demo/info").json()["user"]["shared"] is False


def test_sem_login_nao_testa(db_factory):
    c = new_client()
    assert c.post("/api/demo/detect", data={"sample": "carro-sem-cinto-1"}).status_code == 401
    assert c.get("/teste", follow_redirects=False).status_code == 303


# ── Correções da revisão de segurança ────────────────────────────────────────

def test_thread_antiga_nao_escreve_na_sessao_seguinte(admin, monkeypatch):
    """Thread de um vídeo da equipe que demora a parar não pode mandar quadros para o visitante."""
    import threading as th
    monkeypatch.setitem(live._live_state, "session", 7)
    monkeypatch.setitem(live._live_state, "running", True)
    monkeypatch.setitem(live._live_state, "camera_id", "video:IMG_campus.mov")
    monkeypatch.setattr(live, "_get_detector", lambda: None)
    pronto, solta = th.Event(), th.Event()

    class CapLenta:   # devolve um quadro só depois que a sessão nova começou
        def __init__(self, *a): pass
        def isOpened(self): return True
        def get(self, *_): return 30.0
        def read(self):
            pronto.set(); solta.wait(5)
            return True, np.zeros((48, 64, 3), np.uint8)
        def grab(self): return True
        def release(self): pass

    monkeypatch.setattr(live.cv2, "VideoCapture", CapLenta)
    t = th.Thread(target=live._live_processing_loop, args=("file:/x.mov", "video:IMG_campus.mov"), daemon=True)
    t.start()
    assert pronto.wait(5)
    with live._state_lock:   # equipe parou e um visitante abriu uma câmera pública
        live._live_state.update({"running": True, "session": 8, "camera_id": "br101_itajai",
                                 "last_frame_b64": None, "frames_processed": 0})
    solta.set()
    t.join(5)
    assert not t.is_alive()
    assert live._live_state["last_frame_b64"] is None and live._live_state["frames_processed"] == 0
    assert live._live_state["running"] is True   # a thread antiga não derruba a sessão nova
    live._live_state["running"] = False


def test_start_espera_a_thread_anterior(admin, monkeypatch):
    import threading as th
    trava = th.Event()
    velha = th.Thread(target=trava.wait, daemon=True); velha.start()
    monkeypatch.setitem(live._live_state, "thread", velha)
    velha.join = lambda timeout=None: None   # não espera 5 s no teste
    c = visitante()
    r = c.post("/api/live/start", params={"camera_id": "br101_itajai"})
    assert r.status_code == 409 and r.json()["code"] == "busy"
    trava.set(); velha.join()


def test_equipe_assume_camera_do_visitante(admin, monkeypatch):
    monkeypatch.setitem(live._live_state, "running", True)
    monkeypatch.setitem(live._live_state, "camera_id", "br101_itajai")
    monkeypatch.setitem(live._live_state, "started_by_role", "visitante")
    monkeypatch.setitem(live._live_state, "persist", False)
    r = admin.post("/api/live/start", params={"camera_id": "br101_itajai"})
    assert r.json()["status"] == "taken_over"
    assert live._live_state["persist"] is True and live._live_state["started_by_role"] == "admin"
    assert visitante().post("/api/live/stop").status_code == 403


@pytest.mark.parametrize("url", ["/static/demo/../index.html", "/static/demo/%2e%2e/index.html",
                                 "/static/demo/../campus_muzambinho.geojson", "/static/demo/CREDITOS.md",
                                 "/static/teste.html", "/static/index.html"])
def test_visitante_so_le_os_arquivos_de_exemplo(admin, url):
    c = visitante()
    assert c.get(url).status_code == 403, url


def test_corpo_grande_recusado_antes_de_ler(admin):
    c = visitante()
    r = c.post("/api/demo/detect", content=b"x" * 100, headers={"content-length": str(50 * 1024 * 1024),
                                                                  "content-type": "application/octet-stream"})
    assert r.status_code == 413
    r = new_client().post("/api/auth/register", content=b"{" + b" " * (70 * 1024) + b"}",
                          headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_link_demo_nao_enche_a_auditoria(admin, db_factory):
    for _ in range(3):
        demo()
    assert db_factory().query(AuditLogModel).filter_by(action="demo_login").count() == 0


# ── Revisão de UX ────────────────────────────────────────────────────────────

def test_so_quem_abriu_fecha_a_camera(admin, monkeypatch):
    class FakeThread:
        def __init__(self, target=None, args=(), **kw): pass
        def start(self): pass
        def is_alive(self): return False
    monkeypatch.setattr(live.threading, "Thread", FakeThread)
    a, b = demo(), demo()      # mesma conta compartilhada, sessões diferentes
    assert a.post("/api/live/start", params={"camera_id": "br101_itajai"}).status_code == 200
    assert a.get("/api/live/status").json()["opened_by_me"] is True
    assert b.get("/api/live/status").json()["opened_by_me"] is False
    assert b.post("/api/live/stop").status_code == 403
    assert a.post("/api/live/stop").json()["status"] == "stopped"


def test_visitante_nao_ve_camera_sintetica(admin):
    cams = visitante().get("/api/live/cameras").json()["cameras"]
    assert "demo_synthetic" not in {c["id"] for c in cams}
    assert all("(Real)" not in c["label"] for c in cams)


def test_resumo_nao_mostra_com_cinto_em_foto_de_moto():
    dets = [{"category": "motorcycle"}, {"category": "seatbelt_ok"}, {"category": "helmet_violation"}]
    assert demo_api._summary(dets) == {"moto": 1, "sem capacete": 1}
    assert demo_api._summary(dets + [{"category": "vehicle"}])["com cinto"] == 1
