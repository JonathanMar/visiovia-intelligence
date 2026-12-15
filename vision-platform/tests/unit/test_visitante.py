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
    live._public_sessions.clear()
    live._visitor_cam.clear()
    yield
    for st in live._public_sessions.values():
        st["running"] = False
    live._public_sessions.clear()
    live._visitor_cam.clear()


class FakeThread:
    def __init__(self, target=None, args=(), **kw):
        self.args = args

    def start(self):
        pass

    def is_alive(self):
        return False


@pytest.fixture
def sem_threads(monkeypatch):
    monkeypatch.setattr(live.threading, "Thread", FakeThread)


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
    assert len(info["samples"]) == 20 and {s["kind"] for s in info["samples"]} == {"capacete", "cinto", "celular", "outras"}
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


def test_status_e_stream_escondem_video_da_equipe(admin, monkeypatch, sem_threads):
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
    # não para nem troca a câmera da equipe; abre a câmera pública em sessão própria
    assert c.post("/api/live/stop").status_code == 403
    r = c.post("/api/live/start", params={"camera_id": "br101_itajai"})
    assert r.status_code == 200 and r.json()["status"] == "started"
    assert admin.get("/api/live/status").json()["camera_id"] == "video:IMG_campus.mov"
    assert c.get("/api/live/status").json()["camera_id"] == "br101_itajai"


def test_camera_publica_aberta_pela_equipe_nao_fecha(admin, monkeypatch):
    monkeypatch.setitem(live._live_state, "running", True)
    monkeypatch.setitem(live._live_state, "camera_id", "br101_itajai")
    monkeypatch.setitem(live._live_state, "started_by_role", "operador")
    c = visitante()
    assert c.get("/api/live/status").json()["camera_id"] == "br101_itajai"   # pode assistir
    assert c.post("/api/live/stop").status_code == 403


def test_visitante_abre_camera_publica_sem_gravar(admin, sem_threads):
    c = visitante()
    r = c.post("/api/live/start", params={"camera_id": "br101_itajai"})
    assert r.status_code == 200, r.text
    st = live._public_sessions["br101_itajai"]
    assert st["persist"] is False and st["started_by_role"] == "visitante"
    assert live._live_state["running"] is False          # a sessão da equipe não é usada
    assert c.post("/api/live/stop").json()["status"] == "stopped"
    assert st["running"] is False
    # a equipe grava normalmente
    assert admin.post("/api/live/start", params={"camera_id": "br101_itajai"}).status_code == 200
    assert live._live_state["persist"] is True
    live._live_state["running"] = False


def test_varias_cameras_publicas_ao_mesmo_tempo(admin, sem_threads, monkeypatch):
    monkeypatch.setattr(settings, "DEMO_LIVE_MAX_SESSIONS", 2)
    a, b, c = demo(), demo(), demo()
    assert a.post("/api/live/start", params={"camera_id": "br101_itajai"}).json()["status"] == "started"
    assert b.post("/api/live/start", params={"camera_id": "tubarao_cruzamento"}).json()["status"] == "started"
    assert a.get("/api/live/status").json()["camera_id"] == "br101_itajai"
    assert b.get("/api/live/status").json()["camera_id"] == "tubarao_cruzamento"
    # limite atingido: avisa quais estão abertas
    r = c.post("/api/live/start", params={"camera_id": "itaocara_rotatoria"})
    assert r.status_code == 409 and set(r.json()["in_use"]) == {"br101_itajai", "tubarao_cruzamento"}
    # escolher uma já aberta: assiste junto
    r = c.post("/api/live/start", params={"camera_id": "tubarao_cruzamento"})
    assert r.json()["status"] == "already_running" and r.json()["opened_by_me"] is False
    assert c.get("/api/live/status").json()["camera_id"] == "tubarao_cruzamento"


def test_camera_fecha_quando_o_ultimo_sai(admin, sem_threads):
    a, b = demo(), demo()
    a.post("/api/live/start", params={"camera_id": "br101_itajai"})
    b.post("/api/live/start", params={"camera_id": "br101_itajai"})
    st = live._public_sessions["br101_itajai"]
    assert a.post("/api/live/stop").json()["status"] == "stopped"
    assert st["running"] is True                         # b ainda assiste
    assert b.post("/api/live/stop").json()["status"] == "stopped"
    assert st["running"] is False


def test_trocar_de_camera_libera_a_anterior(admin, sem_threads):
    a = demo()
    a.post("/api/live/start", params={"camera_id": "br101_itajai"})
    a.post("/api/live/start", params={"camera_id": "tubarao_cruzamento"})
    assert live._public_sessions["br101_itajai"]["running"] is False
    assert live._public_sessions["tubarao_cruzamento"]["running"] is True


def test_laco_da_camera_publica_usa_o_proprio_estado(monkeypatch):
    """O laço escreve só na sessão dele: a da equipe não muda."""
    monkeypatch.setattr(live, "_get_detector", lambda: None)

    class Cap:
        def __init__(self, *a): pass
        def isOpened(self): return True
        def get(self, *_): return 30.0
        def read(self): return True, np.zeros((48, 64, 3), np.uint8)
        def grab(self): return True
        def release(self): pass

    monkeypatch.setattr(live.cv2, "VideoCapture", Cap)
    st = {**live.copy.deepcopy(live._BASE_STATE), "running": True, "session": 1, "public_session": True,
          "camera_id": "br101_itajai", "persist": False, "viewers": {"x": live.time.time()}}
    live._public_sessions["br101_itajai"] = st
    antes = dict(live._live_state)
    live._live_processing_loop("rtsp://exemplo", "br101_itajai", st)
    assert st["running"] is False and "Modelo COCO" in (st["error"] or "")
    assert "br101_itajai" not in live._public_sessions          # sessão encerrada sai da lista
    assert live._live_state["error"] == antes["error"] and live._live_state["running"] == antes["running"]


def test_camera_sem_ninguem_assistindo_fecha(monkeypatch):
    monkeypatch.setattr(live, "_get_detector", lambda: None)

    class Cap:
        def __init__(self, *a): pass
        def isOpened(self): return True
        def get(self, *_): return 30.0
        def read(self): raise AssertionError("não devia ler quadro")
        def release(self): pass

    monkeypatch.setattr(live.cv2, "VideoCapture", Cap)
    velho = live.time.time() - live.VIEWER_TIMEOUT_S - 5
    st = {**live.copy.deepcopy(live._BASE_STATE), "running": True, "session": 1, "public_session": True,
          "camera_id": "br101_itajai", "persist": False, "viewers": {"x": velho}, "started_at": velho}
    live._live_processing_loop("rtsp://exemplo", "br101_itajai", st)
    assert st["running"] is False and not st["error"]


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


def test_infracao_de_modelo_extra_vem_marcada(admin, db_factory, detector_falso, monkeypatch):
    monkeypatch.setattr(upload_api, "analyze_image", lambda frame, dets, **kw: (
        [{"label": "R-1", "category": "traffic_sign_stop_violation", "display": "Placa PARE ignorada",
          "confidence": 0.7, "bbox": [2, 2, 9, 9], "source_model": "plugin:placas"},
         {"label": "R-19", "category": "traffic_sign_speed", "display": "Placa de velocidade",
          "confidence": 0.7, "bbox": [2, 2, 9, 9], "source_model": "plugin:placas"}], {"placas": True}))
    d = demo().post("/api/demo/detect", data={"sample": "moto-sem-capacete-1"}).json()
    assert d["summary"]["Placa PARE ignorada"] == 1 and d["summary"]["Placa de velocidade"] == 1
    assert d["violations"] == ["Placa PARE ignorada"]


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


def test_exemplos_do_campus_vem_primeiro_e_tem_creditos():
    ids = [i for i, _, _ in demo_api.SAMPLES]
    campus = [i for i in ids if i.startswith("campus-")]
    assert len(campus) >= 6
    # dentro de cada tipo, os do campus aparecem antes dos de datasets públicos
    for kind in {k for _, _, k in demo_api.SAMPLES}:
        lst = [i.startswith("campus-") for i, _, k in demo_api.SAMPLES if k == kind]
        assert lst == sorted(lst, reverse=True)
    creditos = (demo_api.DEMO_DIR / "CREDITOS.md").read_text(encoding="utf-8")
    assert "campus-*.jpg" in creditos and "rostos borrados" in creditos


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


def test_start_espera_a_thread_anterior(admin, monkeypatch):   # sessão da equipe
    import threading as th
    trava = th.Event()
    velha = th.Thread(target=trava.wait, daemon=True); velha.start()
    monkeypatch.setitem(live._live_state, "thread", velha)
    velha.join = lambda timeout=None: None   # não espera 5 s no teste
    r = admin.post("/api/live/start", params={"camera_id": "br101_itajai"})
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

def test_quem_entra_depois_assiste_junto(admin, sem_threads):
    a, b = demo(), demo()      # mesma conta compartilhada, sessões diferentes
    assert a.post("/api/live/start", params={"camera_id": "br101_itajai"}).status_code == 200
    assert a.get("/api/live/status").json()["opened_by_me"] is True
    r = b.post("/api/live/start", params={"camera_id": "br101_itajai"})
    assert r.json()["status"] == "already_running"
    assert b.get("/api/live/status").json()["opened_by_me"] is False
    assert b.post("/api/live/stop").json()["status"] == "stopped"     # b sai; a continua
    assert live._public_sessions["br101_itajai"]["running"] is True


def test_visitante_nao_ve_camera_sintetica(admin):
    cams = visitante().get("/api/live/cameras").json()["cameras"]
    assert "demo_synthetic" not in {c["id"] for c in cams}
    assert all("(Real)" not in c["label"] for c in cams)


def test_resumo_nao_mostra_com_cinto_em_foto_de_moto():
    dets = [{"category": "motorcycle"}, {"category": "seatbelt_ok"}, {"category": "helmet_violation"}]
    assert demo_api._summary(dets) == {"moto": 1, "sem capacete": 1}
    assert demo_api._summary(dets + [{"category": "vehicle"}])["com cinto"] == 1


def test_visitante_nao_descobre_nome_de_video_em_processamento(admin, sem_threads, monkeypatch):
    monkeypatch.setitem(live._live_state, "running", True)
    monkeypatch.setitem(live._live_state, "camera_id", "video:IMG_campus.mov")
    monkeypatch.setitem(live._live_state, "camera_label", "Vídeo gravado: IMG_campus.mov")
    r = visitante().post("/api/live/start", params={"camera_id": "video:IMG_campus.mov"})
    assert r.status_code in (403, 404) and "IMG_campus" not in r.text.replace("video:IMG_campus.mov", "")
    assert "Vídeo gravado" not in r.text


def test_lista_marca_cameras_abertas(admin, sem_threads):
    a = demo()
    a.post("/api/live/start", params={"camera_id": "br101_itajai"})
    cams = {c["id"]: c["open"] for c in demo().get("/api/live/cameras").json()["cameras"]}
    assert cams["br101_itajai"] is True and cams["tubarao_cruzamento"] is False


def test_stream_termina_quando_o_visitante_troca_de_camera(admin, sem_threads):
    a = demo()
    a.post("/api/live/start", params={"camera_id": "br101_itajai"})
    st = live._public_sessions["br101_itajai"]
    live._visitor_cam.clear()          # saiu (ou trocou) enquanto o stream estava aberto
    live._visitor_cam["outra"] = "br101_itajai"
    assert st["running"] is True
    # sem mapeamento, o stream cai na sessão da equipe (parada) e encerra sem frames da câmera
    body = a.get("/api/live/stream").text
    assert "event: stopped" in body and "frame" not in body
    assert list(st["viewers"]) == [next(iter(st["viewers"]))]   # não foi re-adicionado como espectador novo


def test_trocar_de_camera_no_limite_usa_a_vaga_da_anterior(admin, sem_threads, monkeypatch):
    import threading as th
    monkeypatch.setattr(settings, "DEMO_LIVE_MAX_SESSIONS", 1)
    a = demo()
    a.post("/api/live/start", params={"camera_id": "br101_itajai"})
    trava = th.Event()
    viva = live._REAL_THREAD(target=trava.wait, daemon=True); viva.start()   # a thread anterior ainda está fechando
    live._public_sessions["br101_itajai"]["thread"] = viva
    r = a.post("/api/live/start", params={"camera_id": "tubarao_cruzamento"})
    assert r.status_code == 200 and r.json()["status"] == "started"
    assert live._public_sessions["br101_itajai"]["running"] is False
    # outro visitante não ganha vaga extra enquanto aquela thread vive
    r = demo().post("/api/live/start", params={"camera_id": "itaocara_rotatoria"})
    assert r.status_code == 409
    trava.set(); viva.join()


# ── Painel de infrações ao lado da câmera ───────────────────────────────────

def test_monitoradas_dependem_da_configuracao():
    m = live._monitored(True, True, True, False, "subindo",
                        [{"kind": "crosswalk"}, {"kind": "sidewalk"}], [{"kind": "forbidden"}, {"kind": "stop"}])
    assert m[:4] == ["speed_violation", "helmet_violation", "moto_overload_violation", "seatbelt_violation"]
    assert live._monitored(False, False, False, False, None, [], []) == ["moto_overload_violation"]
    assert {"wrong_way_violation", "forbidden_crossing_violation", "stop_sign_violation", "sidewalk_violation",
            "pedestrian_priority_violation", "crosswalk_stop_violation"} <= set(m)
    assert "phone_violation" not in m


def test_monitoradas_faixas_cruzamento_e_linha_continua():
    m = live._monitored(False, False, False, False, None,
                        [{"kind": "bike_lane"}, {"kind": "bus_lane"}, {"kind": "bus_stop"}, {"kind": "intersection"}],
                        [{"kind": "solid"}, {"kind": "red_light"}])
    assert {"bike_lane_violation", "bus_lane_violation", "bus_stop_violation", "intersection_block_violation",
            "solid_line_violation", "red_light_violation"} <= set(m)
    for c in m:                                    # todo item monitorado tem nome no painel
        assert c in live.INFRACTION_LABELS


def test_desenha_zonas_e_linha_novas():
    import numpy as np
    from domain.zone_rules import RuleLine, Zone, ZoneRuleEngine
    sq = ((0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6))
    eng = ZoneRuleEngine([Zone(k, k, sq) for k in ("bike_lane", "bus_lane", "bus_stop", "intersection")],
                         lines=[RuleLine("c", "solid", ((0.5, 0.1), (0.5, 0.9)))])
    img = np.zeros((120, 160, 3), np.uint8)
    live._draw_zones(img, eng, [], True)
    assert img.any()


def test_item_de_infracao_tem_rotulo_foto_e_velocidade():
    img = np.full((720, 1280, 3), 120, np.uint8)
    it = live._infraction_item({"category": "speed_violation", "label": "car", "speed_kmh": 71.6,
                                "bbox": [100, 100, 400, 300]}, img, 7)
    assert it["id"] == 7 and it["rotulo"] == "Excesso de velocidade" and it["veiculo"] == "carro"
    assert it["detalhe"] == "72 km/h" and it["foto"] and len(it["foto"]) < 20000 and it["ts"] > 0
    norm = live._infraction_item({"category": "sidewalk_violation", "label": "car",
                                  "bbox": [0.1, 0.1, 0.3, 0.4]}, img, 9)       # caixa normalizada (laço)
    assert norm["foto"] and norm["rotulo"] == "Na calçada"
    it = live._infraction_item({"category": "helmet_violation", "label": "BikesNoHelmets", "bbox": [0, 0, 2, 2]}, img, 8)
    assert it["rotulo"] == "Sem capacete" and it["foto"] is None      # caixa pequena demais: sem recorte


def test_stream_e_status_mandam_as_infracoes(admin, sem_threads):
    import json as _json
    import threading as th
    a = demo()
    a.post("/api/live/start", params={"camera_id": "tubarao_cruzamento"})
    st = live._public_sessions["tubarao_cruzamento"]

    def item(i):
        return {"id": i, "categoria": "forbidden_crossing_violation", "rotulo": "Movimento proibido",
                "veiculo": "moto", "detalhe": "", "ts": 1.0, "foto": None}
    st.update({"infractions": [item(1), item(2)], "infractions_seq": 2, "last_frame_b64": "QUFB",
               "infraction_counts": {"forbidden_crossing_violation": 2}, "monitored": ["forbidden_crossing_violation"]})
    status = a.get("/api/live/status").json()
    assert [i["id"] for i in status["infractions"]] == [1, 2] and status["infr_session"]

    def muda():   # novo quadro sem infração nova; depois a sessão recomeça (ids voltam a 1); depois fecha
        live.time.sleep(0.3)
        with live._state_lock:
            st["last_frame_b64"] = "QkJC"
        live.time.sleep(0.3)
        with live._state_lock:
            st.update({"started_at": st["started_at"] + 1, "infractions": [item(1)], "infractions_seq": 1,
                       "last_frame_b64": "Q0ND"})
        live.time.sleep(0.3)
        with live._state_lock:
            st["running"] = False
    live._REAL_THREAD(target=muda, daemon=True).start()   # sem_threads troca threading.Thread
    datas = [_json.loads(l[6:]) for l in a.get("/api/live/stream").text.splitlines() if l.startswith("data: {\"frame")]
    enviados = [[i["id"] for i in d["infractions_new"]] for d in datas]
    assert enviados[0] == [1, 2]                 # ao entrar: histórico da sessão
    assert enviados[1] == []                     # quadro seguinte: nada repetido
    assert enviados[2] == [1]                    # sessão nova: recomeça do 1
    assert datas[2]["infr_session"] != datas[0]["infr_session"]


def test_imagem_transmitida_e_reduzida(monkeypatch):
    monkeypatch.setattr(settings, "LIVE_STREAM_MAX_WIDTH", 640)
    assert live._stream_view(np.zeros((720, 1280, 3), np.uint8)).shape == (360, 640, 3)
    assert live._stream_view(np.zeros((240, 320, 3), np.uint8)).shape == (240, 320, 3)   # não amplia
    monkeypatch.setattr(settings, "LIVE_STREAM_MAX_WIDTH", 0)
    assert live._stream_view(np.zeros((720, 1280, 3), np.uint8)).shape == (720, 1280, 3)


# ── Stream direto pelo túnel (a Vercel segura o SSE) ─────────────────────────

PROXY_HDRS = {"host": "pop-os-1.tail93ef9e.ts.net", "x-forwarded-host": "visiovia-intelligence.vercel.app"}


@pytest.fixture(autouse=True)
def _tunel_fixo(monkeypatch):
    from core import stream_ticket as stk
    monkeypatch.setattr(stk, "_tailnet_host", lambda: "pop-os-1.tail93ef9e.ts.net")


def test_origem_direta_so_atras_de_proxy(monkeypatch):
    from core import stream_ticket as stk
    monkeypatch.setattr(settings, "LIVE_DIRECT_STREAM_ORIGIN", "")
    assert stk.direct_origin(PROXY_HDRS) == "https://pop-os-1.tail93ef9e.ts.net"
    # pela Vercel o Host pode ser o do site: o nome do túnel vem do tailscale, não do cabeçalho
    assert stk.direct_origin({"host": "visiovia-intelligence.vercel.app",
                              "x-forwarded-host": "visiovia-intelligence.vercel.app"}) == "https://pop-os-1.tail93ef9e.ts.net"
    assert stk.direct_origin({"host": "pop-os-1.tail93ef9e.ts.net"}) == "https://pop-os-1.tail93ef9e.ts.net"  # sem Origin
    assert stk.direct_origin({"origin": "https://visiovia-intelligence.vercel.app"}) == "https://pop-os-1.tail93ef9e.ts.net"
    assert stk.direct_origin({"origin": "https://pop-os-1.tail93ef9e.ts.net"}) is None   # página já no túnel
    assert stk.direct_origin({"origin": "http://192.168.0.10:8000", "host": "192.168.0.10:8000"}) is None  # rede local
    monkeypatch.setattr(stk, "_tailnet_host", lambda: None)                            # sem tailscale
    assert stk.direct_origin(PROXY_HDRS) is None
    monkeypatch.setattr(settings, "LIVE_DIRECT_STREAM_ORIGIN", "https://tunel.exemplo.ts.net")
    assert stk.direct_origin(PROXY_HDRS) == "https://tunel.exemplo.ts.net"
    monkeypatch.setattr(settings, "LIVE_DIRECT_STREAM_ORIGIN", "off")
    assert stk.direct_origin(PROXY_HDRS) is None


def test_ticket_abre_so_o_stream(admin, sem_threads, monkeypatch):
    from test_auth import new_client as novo
    monkeypatch.setattr(settings, "LIVE_DIRECT_STREAM_ORIGIN", "")
    a = demo()
    assert a.post("/api/live/stream-ticket",
                  headers={"origin": "https://pop-os-1.tail93ef9e.ts.net",
                           "host": "pop-os-1.tail93ef9e.ts.net"}).json()["url"] is None   # página no túnel
    url = a.post("/api/live/stream-ticket", headers=PROXY_HDRS).json()["url"]
    assert url.startswith("https://pop-os-1.tail93ef9e.ts.net/api/live/stream?ticket=")
    ticket = url.split("ticket=")[1]
    a.post("/api/live/start", params={"camera_id": "br101_itajai"})
    live._public_sessions["br101_itajai"]["running"] = False       # o stream termina logo
    sem_cookie = novo()
    r = sem_cookie.get("/api/live/stream", params={"ticket": ticket})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"
    assert "event: stopped" in r.text                                # entrou como o visitante
    # o ticket não abre outras rotas nem vale se inventado
    assert sem_cookie.get("/api/live/status", params={"ticket": ticket}).status_code == 401
    assert sem_cookie.get("/api/live/stream", params={"ticket": "inventado"}).status_code == 401
    # depois do logout a sessão morre e o ticket junto
    a.post("/api/auth/logout")
    assert sem_cookie.get("/api/live/stream", params={"ticket": ticket}).status_code == 401


def test_csp_libera_o_tunel_so_atras_de_proxy(admin):
    c = demo()
    csp = c.get("/teste", headers=PROXY_HDRS).headers["content-security-policy"]
    assert "connect-src 'self' https://pop-os-1.tail93ef9e.ts.net " in csp
    sem_tunel = __import__("core.stream_ticket", fromlist=["x"])
    sem_tunel._tailnet_host, antes = (lambda: None), sem_tunel._tailnet_host
    try:
        assert "ts.net" not in c.get("/teste").headers["content-security-policy"]
    finally:
        sem_tunel._tailnet_host = antes


def test_tickets_limitados_por_sessao_e_fora_do_log():
    import logging
    from core import stream_ticket as stk
    ts = [stk.issue("sessao-x") for _ in range(8)]
    assert sum(1 for t in ts if stk.redeem(t)) == 5                  # só os 5 mais novos valem
    assert stk.redeem(ts[-1]) == "sessao-x" and stk.redeem(ts[0]) is None
    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                            ("1.2.3.4", "GET", f"/api/live/stream?ticket={ts[-1]}", "1.1", 200), None)
    for f in logging.getLogger("uvicorn.access").filters:
        f.filter(rec)
    assert ts[-1] not in rec.getMessage() and "ticket=***" in rec.getMessage()


def test_cookie_com_ticket_falso_nao_ganha_cors(admin, sem_threads):
    a = demo()
    a.post("/api/live/start", params={"camera_id": "br101_itajai"})
    live._public_sessions["br101_itajai"]["running"] = False
    r = a.get("/api/live/stream", params={"ticket": "qualquer"})   # autenticado pelo cookie
    assert r.status_code == 200 and "access-control-allow-origin" not in r.headers


# ── Testar com imagens: especialista coerente com o veículo ──────────────────

class _Esp:
    """Especialista falso: devolve as caixas dadas (imagem inteira) e nada nos recortes."""
    def __init__(self, name, dets):
        self.name, self.dets, self.enabled = name, dets, True

    def detect(self, frame, regions=(), full_frame=True):
        return [dict(d, source_model=self.name) for d in self.dets]


def test_capacete_em_carro_e_cinto_em_moto_sao_descartados():
    from infrastructure.detectors.specialists import analyze_image
    img = np.zeros((1000, 1000, 3), np.uint8)
    coco = [{"label": "car", "bbox": [0.05, 0.4, 0.45, 0.9]},
            {"label": "motorcycle", "bbox": [0.6, 0.6, 0.9, 0.95]}]
    capacete = _Esp("helmet", [{"label": "BikesHelmets", "confidence": 0.5, "bbox": [0.1, 0.45, 0.4, 0.85]},   # no carro
                               {"label": "BikesNoHelmets", "confidence": 0.8, "bbox": [0.7, 0.3, 0.8, 0.4]}])  # piloto
    cinto = _Esp("seatbelt", [{"label": "person_with_seatbelt", "confidence": 0.4, "bbox": [0.7, 0.8, 0.8, 0.9]},  # na moto
                              {"label": "person_without_seatbelt", "confidence": 0.7, "bbox": [0.2, 0.5, 0.3, 0.6]}])  # no carro
    dets, _ = analyze_image(img, coco, capacete, cinto)
    assert sorted(d["label"] for d in dets) == ["BikesNoHelmets", "person_without_seatbelt"]


def test_foto_sem_veiculo_fica_com_o_modelo_mais_confiante():
    from infrastructure.detectors.specialists import analyze_image
    img = np.zeros((500, 500, 3), np.uint8)
    capacete = _Esp("helmet", [{"label": "BikesNoHelmets", "confidence": 0.9, "bbox": [0.3, 0.1, 0.6, 0.4]}])
    cinto = _Esp("seatbelt", [{"label": "person_with_seatbelt", "confidence": 0.4, "bbox": [0.3, 0.5, 0.6, 0.9]}])
    dets, _ = analyze_image(img, [{"label": "person", "bbox": [0.2, 0.1, 0.7, 0.95]}], capacete, cinto)
    assert [d["label"] for d in dets] == ["BikesNoHelmets"]


def test_resumo_conta_piloto_com_capacete_separado_da_moto():
    dets = [{"label": "motorcycle", "category": "motorcycle"},
            {"label": "BikesHelmets", "category": "motorcycle"}, {"label": "BikesHelmets", "category": "motorcycle"},
            {"label": "BikesNoHelmets", "category": "helmet_violation"}]
    assert demo_api._summary(dets) == {"moto": 1, "com capacete": 2, "sem capacete": 1}


def test_linha_continua_rotulada_como_continua_no_video(monkeypatch):
    import numpy as np
    from domain.zone_rules import RuleLine, Zone, ZoneRuleEngine
    textos = []
    real = live.cv2.putText
    monkeypatch.setattr(live.cv2, "putText", lambda img, t, *a, **k: (textos.append(t), real(img, t, *a, **k)))
    eng = ZoneRuleEngine([Zone("ponto de ônibus 1", "bus_stop", ((0.4, 0.4), (0.6, 0.4), (0.6, 0.6)))],
                         lines=[RuleLine("linha contínua 1", "solid", ((0.5, 0.1), (0.5, 0.9)))])
    live._draw_zones(np.zeros((120, 160, 3), np.uint8), eng, [], True)
    assert "linha continua 1: CONTINUA" in textos and "ponto de onibus 1" in textos
    assert all(t.isascii() for t in textos)


def test_parametro_ruim_no_arquivo_e_ignorado_e_reconstrucao_mantem_votos():
    eng = live._build_zone_engine([], {"bus_vote_frac": "x", "bus_stop_dwell_s": 30})
    assert eng.params.bus_vote_frac == 0.2 and eng.params.bus_stop_dwell_s == 30
    eng._bus_votes[7] = [5, 6]
    novo = live._build_zone_engine([], {}, previous=eng)
    assert novo._bus_votes == {7: [5, 6]}


def test_semaforo_no_video_mostra_estado_em_texto_e_nome_na_caixa(monkeypatch):
    import numpy as np
    from domain.zone_rules import RuleLine, ZoneRuleEngine
    textos = []
    real = live.cv2.putText
    monkeypatch.setattr(live.cv2, "putText", lambda img, t, *a, **k: (textos.append(t), real(img, t, *a, **k)))
    ln = RuleLine("semáforo 1", "red_light", ((0.2, 0.5), (0.8, 0.5)), "descendo", light=(0.1, 0.1, 0.12, 0.15))
    eng = ZoneRuleEngine(lines=[ln])
    for i in range(3):
        eng.update([], i, i * 0.1, light_colors={"semáforo 1": "green"})
    live._draw_zones(np.zeros((200, 300, 3), np.uint8), eng, [], True)
    assert "semaforo 1: VERDE" in textos and "semaforo 1" in textos


def test_arquivo_com_numero_gigante_ou_nome_repetido_nao_derruba_as_regras():
    luz = [0.1, 0.1, 0.12, 0.15]
    lines = [{"name": "s", "kind": "red_light", "points": [[0.2, 0.5], [0.8, 0.5]], "direction": "descendo", "light": luz},
             {"name": "s", "kind": "red_light", "points": [[0.2, 0.6], [0.8, 0.6]], "direction": "descendo", "light": luz},
             {"name": "x", "kind": "red_light", "points": [[0.2, 0.5], [0.8, 0.5]], "direction": "descendo",
              "light": [10 ** 400, 0, 0, 0]}]
    eng = live._build_zone_engine([{"name": "z", "kind": "sidewalk", "points": [[10 ** 400, 0], [1, 0], [0, 1]]}], {}, None, lines)
    assert [ln.name for ln in eng.lines] == ["s"] and eng.zones == []


def test_limites_de_zonas_e_linhas_na_api():
    import pydantic
    ln = {"name": "l", "kind": "solid", "points": [[0.1, 0.1], [0.9, 0.9]]}
    with pytest.raises(pydantic.ValidationError):
        live.ZonesConfigRequest(lines=[ln] * 31)
    with pytest.raises(pydantic.ValidationError):
        live.ZonesConfigRequest(lines=[{**ln, "name": "n" * 81}])
    assert len(live.ZonesConfigRequest(lines=[ln] * 30).lines) == 30


def test_lista_de_tipos_no_teste_de_imagens_acompanha_o_sistema():
    import re
    html = open(os.path.join(os.path.dirname(__file__), "../../services/inference-service/static/teste.html"),
                encoding="utf-8").read()
    bloco = html[html.index('<details class="tipos"'):html.index("</details>")]
    cats = re.findall(r'<li data-cat="([^"]+)"', bloco)
    assert len(cats) == len(set(cats)) == len(re.findall(r"<li", bloco))
    assert set(cats) == set(live.INFRACTION_LABELS)           # categoria nova: acrescente na lista
    assert f"({len(cats)} infrações)" in bloco
    for cam in set(re.findall(r'data-cam="([^"]+)"', bloco)):
        assert cam in live.PUBLIC_CAMERAS and live.PUBLIC_CAMERAS[cam]["url"] != "synthetic", cam
    # Vale para os padrões do código: se a equipe salvar zonas destas câmeras em validacao/zonas.json,
    # elas substituem os padrões e a lista precisa ser revista.
    # quem é citado como "já configurado" tem mesmo a regra na câmera
    regras = {"tubarao_cruzamento": {"red_light", "forbidden", "crosswalk"}, "natal_prudente": {"crosswalk"},
              "itaocara_rotatoria": {"stop"}}
    for cam, kinds in regras.items():
        r = live.PUBLIC_CAMERAS[cam]["rules"]
        assert kinds <= {z["kind"] for z in r["zones"]} | {l["kind"] for l in r["lines"]}
    for cam in ("br101_itajai", "tamoios_sp"):
        assert live.PUBLIC_CAMERAS[cam].get("speed") is not False


def test_prints_de_infracao_existem_e_visitante_pode_abrir(admin):
    import re
    base = os.path.join(os.path.dirname(__file__), "../../services/inference-service")
    with open(os.path.join(base, "static/teste.html"), encoding="utf-8") as fh:
        html = fh.read()
    ini = html.index('<div class="prints"')
    bloco = html[ini:html.index("</section>", ini)]
    imgs = set(re.findall(r'src="(/static/demo/[^"]+)"', bloco))
    assert len(imgs) == 6
    c = visitante()
    for src in imgs:
        assert os.path.isfile(os.path.join(base, src.lstrip("/"))), src
        assert c.get(src).status_code == 200, src                  # passa pelo controle de acesso
    assert 'class="badge-sim">simulação</span>' in bloco             # aviso visível, não só no alt
    assert bloco.count('alt="Simulação:') == 6


def test_teste_de_imagens_tem_visor_envio_e_resultado_escapado():
    import re
    html = open(os.path.join(os.path.dirname(__file__), "../../services/inference-service/static/teste.html"),
                encoding="utf-8").read()
    for el in ('id="samples"', 'id="viewer"', 'id="result"', 'id="drop"', 'id="zoombox"', 'id="start-first"',
               'id="pick-photo"', 'id="f-photo"', 'id="camera-btn"'):
        assert el in html, el
    assert 'id="img-live" role="status" aria-live="polite"' in html     # anúncio curto, não o painel inteiro
    ini = html.index("  // ── Imagens"); js = html[ini:html.index("  // ── Animais", ini)]
    # o que vem da API ou do nome do exemplo nunca vai cru para o innerHTML
    html_js = "\n".join(ln for ln in js.splitlines() if ".textContent =" not in ln)   # textContent não interpreta HTML
    cru = re.findall(r"\$\{\s*(s\.(?:label|url|id)|place|what|title|sub|msg|e\.message|d\.preview)\s*\}", html_js)
    assert cru == []
    assert "esc(s.label)" in js and "esc(title)" in js and "esc(msg)" in js
    # certeza mostrada em % e nunca acima de 100, venha a API em 0–1 ou 0–100
    assert "Math.min(100" in js


# ── Mapa 3D do campus no /teste ────────────────────────────────────────────

@pytest.fixture
def campus_com_dados(db_factory, monkeypatch, tmp_path):
    import json
    import api.campus as campus_api
    monkeypatch.setattr(campus_api, "SessionLocal", db_factory)
    monkeypatch.setattr(settings, "CAMPUS_LOCATIONS_PATH", str(tmp_path / "locais_campus.json"))
    monkeypatch.setitem(demo_api._campus_cache, "data", None)
    (tmp_path / "locais_campus.json").write_text(json.dumps({
        "celular:auditorio": {"lat": -21.3513, "lon": -46.5288, "place": "Auditório", "note": "anotação interna",
                              "updated_by": "jonathan", "recordings": [{"file": "IMG_1234_auditorio.MOV", "seconds": 24.0}]},
        "video:camera_fixa.mp4": {"lat": -21.3509, "lon": -46.5272, "place": "Portaria"},   # não encenado: fora
        "celular:img-9999": {"lat": None, "lon": None, "pending": True,                   # sem local: id vem do arquivo
                             "recordings": [{"file": "IMG_9999.MOV", "seconds": 5.0}]},
    }))
    db = db_factory()
    for cat in ("helmet_violation", "helmet_violation", "seatbelt_violation", "vehicle"):
        db.add(DetectionModel(id=os.urandom(8).hex(), label="x", category=cat, confidence=0.9, bbox=[0, 0, 1, 1],
                              camera_id="celular:auditorio", source_model="t"))
    db.commit(); db.close()


@pytest.mark.parametrize("entrar", [visitante, demo], ids=["cadastro", "link"])
def test_visitante_ve_mapa_do_campus_sem_nada_dos_videos(admin, campus_com_dados, entrar):
    c = entrar()
    assert c.get("/api/campus/map").status_code == 200              # contorno dos prédios (OpenStreetMap)
    r = c.get("/api/demo/campus")
    assert r.status_code == 200, r.text
    d = r.json()
    (loc,) = d["locations"]                                          # o vídeo sem local não aparece
    assert loc["place"] == "Auditório" and loc["violations"] == 3 and loc["videos"] == 1 and loc["seconds"] > 0
    assert loc["by_type"] == {"helmet_violation": 2, "seatbelt_violation": 1}
    assert loc["samples"] and all(s.startswith("campus-auditorio-") for s in loc["samples"])
    assert d["staged"] is True and d["totals"]["violations"] == 3
    texto = r.text
    for segredo in ("IMG_1234", "IMG_9999", "celular:", "anotação interna", "jonathan", "recordings", "pending"):
        assert segredo not in texto, segredo
    # o resto do mapa da equipe continua fechado
    for url in ("/api/campus/hotspots", "/api/campus/locations", "/api/campus/places"):
        assert c.get(url).status_code == 403, url


def test_fotos_do_mapa_existem_nos_exemplos():
    ids = {s[0] for s in demo_api.SAMPLES}
    for prefixo in demo_api.CAMPUS_SAMPLES.values():
        assert any(i.startswith(prefixo) for i in ids), prefixo


def test_pagina_de_teste_tem_mapa_acessivel_e_aviso_de_encenacao():
    html = open(os.path.join(os.path.dirname(__file__), "../../services/inference-service/static/teste.html"), encoding="utf-8").read()
    assert "foram encenadas por voluntários" in html                # não é diagnóstico do campus
    assert 'id="cp-list" aria-label="Locais gravados"' in html      # lista = alternativa ao mapa (teclado/leitor)
    assert "cooperativeGestures: true" in html                      # não prende a rolagem da página
    assert "new IntersectionObserver" in html                       # carrega só quando chega perto
    assert "/api/campus/hotspots" not in html and "/api/campus/locations" not in html


def test_mapa_do_campus_com_banco_fora_responde_503_sem_repetir_consulta(admin, campus_com_dados, monkeypatch):
    c = visitante()
    chamadas = []
    def quebra(req):
        chamadas.append(1); raise RuntimeError("banco fora")
    monkeypatch.setattr(demo_api, "_campus_summary", quebra)
    monkeypatch.setitem(demo_api._campus_cache, "fail", -1e9)
    assert c.get("/api/demo/campus").status_code == 503
    assert c.get("/api/demo/campus").status_code == 503
    assert len(chamadas) == 1                                        # cache negativo de 15 s
