"""Mapa do Campus Muzambinho: GeoJSON, local das gravações e pontos quentes."""

import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_auth import admin, db_factory, make_user, new_client  # noqa: E402,F401

import api.campus as campus_api  # noqa: E402
from core.settings import settings  # noqa: E402
from infrastructure.database.models import AuditLogModel, DetectionModel  # noqa: E402

BIBLIOTECA = {"lat": -21.3500, "lon": -46.5250}


@pytest.fixture
def campus(db_factory, monkeypatch, tmp_path):
    monkeypatch.setattr(campus_api, "SessionLocal", db_factory)
    monkeypatch.setattr(settings, "CAMPUS_LOCATIONS_PATH", str(tmp_path / "locais_campus.json"))
    return db_factory


def _det(db, cam, cat, ok=None):
    db.add(DetectionModel(label=cat, category=cat, confidence=0.9, bbox=[0, 0, 1, 1], camera_id=cam,
                          is_correct=ok, timestamp=datetime.utcnow()))


def test_mapa_e_referencias(admin, campus):
    fc = admin.get("/api/campus/map").json()
    assert fc["type"] == "FeatureCollection"
    prédios = [f for f in fc["features"] if f["properties"]["kind"] == "building" and f["properties"].get("campus")]
    assert len(prédios) >= 15 and all(f["properties"]["height"] > 0 for f in prédios)
    nomes = {p["name"] for p in admin.get("/api/campus/places").json()["places"]}
    assert "Biblioteca Monteiro Lobato" in nomes and "Restaurante Estudantil" in nomes


def test_local_e_pontos_quentes(admin, campus):
    r = admin.put("/api/campus/locations", json={"camera_id": "video:IMG_1.mov", **BIBLIOTECA,
                                                 "place": "Biblioteca Monteiro Lobato"})
    assert r.status_code == 200, r.text
    admin.put("/api/campus/locations", json={"camera_id": "celular:portaria", "lat": -21.351, "lon": -46.527})
    db = campus()
    for _ in range(3):
        _det(db, "video:IMG_1.mov", "helmet_violation")
    _det(db, "video:IMG_1.mov", "helmet_violation", ok=False)      # validado como erro: não conta
    _det(db, "video:IMG_1.mov", "vehicle")                          # objeto, não infração
    _det(db, "celular:portaria", "seatbelt_violation")
    _det(db, "sem_local", "helmet_violation")                       # câmera sem local: fora do mapa
    db.commit()

    d = admin.get("/api/campus/hotspots").json()
    assert d["totals"] == {"locations": 2, "violations": 4, "hours": 0}
    top = d["hotspots"][0]
    assert top["camera_id"] == "video:IMG_1.mov" and top["violations"] == 3
    assert top["violations_by_type"] == {"helmet_violation": 3} and top["objects"] == {"vehicle": 1}
    assert set(d["categories"]) == {"helmet_violation", "seatbelt_violation"}

    so_cinto = admin.get("/api/campus/hotspots?category=seatbelt_violation").json()["hotspots"]
    assert {h["camera_id"]: h["violations"] for h in so_cinto} == {"video:IMG_1.mov": 0, "celular:portaria": 1}

    assert admin.delete("/api/campus/locations?camera_id=celular:portaria").status_code == 200
    assert admin.get("/api/campus/hotspots").json()["totals"]["locations"] == 1
    acoes = {a.action for a in db.query(AuditLogModel).all()}
    assert {"campus_location", "campus_location_removed"} <= acoes


def test_fora_do_campus_e_leitor(admin, campus):
    r = admin.put("/api/campus/locations", json={"camera_id": "x", "lat": -23.55, "lon": -46.63})   # São Paulo
    assert r.status_code == 400
    leitor = make_user(admin, "leitor1", "leitor")
    assert leitor.get("/api/campus/hotspots").status_code == 200
    assert leitor.put("/api/campus/locations", json={"camera_id": "x", **BIBLIOTECA}).status_code == 403


def test_horas_gravadas_normalizam(admin, campus, monkeypatch):
    monkeypatch.setattr(campus_api, "video_seconds", lambda path: 1800.0)   # vídeo de 30 min
    admin.put("/api/campus/locations", json={"camera_id": "video:A.mov", **BIBLIOTECA})
    db = campus()
    for _ in range(5):
        _det(db, "video:A.mov", "helmet_violation")
    db.commit()
    h = admin.get("/api/campus/hotspots").json()["hotspots"][0]
    assert h["recorded_hours"] == 0.5 and h["rate_per_hour"] == 10.0


# ── Upload de vídeo com o local da gravação ──────────────────────────────────

@pytest.fixture
def upload_sem_processar(monkeypatch, tmp_path):
    """Grava o arquivo num diretório temporário e não roda a detecção (só o registro do local)."""
    import api.upload as upload_api
    pasta = tmp_path / "uploads"
    pasta.mkdir()
    monkeypatch.setattr(upload_api, "UPLOAD_DIR", str(pasta))
    monkeypatch.setattr(upload_api, "_process_video_background",
                        lambda *a, **k: upload_api._video_processing_state.update(running=False))
    upload_api._video_processing_state["running"] = False
    return pasta


def _video_curto(path, segundos=2, fps=10):
    import cv2
    import numpy as np
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(segundos * fps):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    return path.read_bytes()


def test_upload_com_local_vai_para_o_mapa(admin, campus, upload_sem_processar, tmp_path):
    dados = _video_curto(tmp_path / "v.mp4")
    r = admin.post("/api/upload/video", files={"file": ("portaria.mp4", dados, "video/mp4")},
                   data={"camera_id": "celular:portaria", "frame_skip": "5", **{k: str(v) for k, v in BIBLIOTECA.items()},
                         "place": "Biblioteca Monteiro Lobato"})
    assert r.status_code == 200, r.text
    loc = admin.get("/api/campus/locations").json()["locations"]["celular:portaria"]
    assert loc["place"] == "Biblioteca Monteiro Lobato"
    assert loc["recordings"][0]["file"] == "portaria.mp4" and abs(loc["recordings"][0]["seconds"] - 2.0) < 0.2
    h = admin.get("/api/campus/hotspots").json()["hotspots"][0]
    assert abs(h["recorded_hours"] - 2 / 3600) < 0.01


def test_upload_sem_local_continua_igual(admin, campus, upload_sem_processar, tmp_path):
    dados = _video_curto(tmp_path / "v.mp4")
    r = admin.post("/api/upload/video", files={"file": ("a.mp4", dados, "video/mp4")}, data={"camera_id": "x"})
    assert r.status_code == 200 and r.json()["location"] is None
    assert admin.get("/api/campus/locations").json()["locations"] == {}


@pytest.mark.parametrize("extra", [{"lat": "-21.35"}, {"lat": "-23.55", "lon": "-46.63"}])
def test_upload_local_invalido_recusa_antes_de_gravar(admin, campus, upload_sem_processar, tmp_path, extra):
    r = admin.post("/api/upload/video", files={"file": ("a.mp4", b"0" * 100, "video/mp4")},
                   data={"camera_id": "x", **extra})
    assert r.status_code == 400
    assert list(upload_sem_processar.iterdir()) == []      # recusado antes de gravar o arquivo


def test_camera_id_com_tamanho_limite(admin, campus):
    r = admin.put("/api/campus/locations", json={"camera_id": "x" * 101, **BIBLIOTECA})
    assert r.status_code == 422


def test_csp_libera_so_o_necessario_para_o_mapa(admin, campus):
    csp = admin.get("/api/campus/places").headers["content-security-policy"]
    d = {p.split()[0]: p.split()[1:] for p in csp.split("; ")}
    assert "blob:" in d["worker-src"] and "https://cdn.jsdelivr.net" in d["style-src"]
    for src in ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/",
                "https://s3.amazonaws.com/elevation-tiles-prod/"):
        assert src in d["img-src"] and src in d["connect-src"]
    # só os caminhos dos tiles, não o host inteiro (outro bucket S3 não serve para exfiltrar)
    assert "https://s3.amazonaws.com" not in d["img-src"] and "https://s3.amazonaws.com" not in d["connect-src"]
    assert "'unsafe-eval'" not in csp and "*" not in csp


# ── Correções da revisão de segurança ────────────────────────────────────────

@pytest.mark.parametrize("cam", ["video:../../etc/passwd", "video:/proc/self/fd/0", "a/b", "x\u202eevil", "video:..mov"])
def test_camera_id_sem_caminho_nem_controle(admin, campus, cam):
    assert admin.put("/api/campus/locations", json={"camera_id": cam, **BIBLIOTECA}).status_code == 422


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO não existe no Windows")
def test_duracao_ignora_fifo_e_fora_da_pasta(campus, tmp_path, monkeypatch):
    fifo = tmp_path / "trava.mov"
    os.mkfifo(fifo)
    assert campus_api.video_seconds(str(fifo)) is None          # não abre: cv2 ficaria bloqueado
    monkeypatch.setattr(settings, "VIDEOS_DIR", str(tmp_path / "videos"))
    assert campus_api._recorded_seconds("video:trava.mov", {}) is None


def test_limite_de_locais(admin, campus, monkeypatch):
    monkeypatch.setattr(campus_api, "MAX_LOCATIONS", 2)
    for i in range(2):
        assert admin.put("/api/campus/locations", json={"camera_id": f"c{i}", **BIBLIOTECA}).status_code == 200
    assert admin.put("/api/campus/locations", json={"camera_id": "c9", **BIBLIOTECA}).status_code == 400
    assert admin.put("/api/campus/locations", json={"camera_id": "c0", **BIBLIOTECA}).status_code == 200   # atualizar pode


def test_leitor_nao_ve_autor_nem_arquivos(admin, campus):
    campus_api.set_location("celular:a", BIBLIOTECA["lat"], BIBLIOTECA["lon"], None, None, "admin",
                            recording={"file": "IMG_0001.mov", "seconds": 10})
    assert admin.get("/api/campus/locations").json()["locations"]["celular:a"]["updated_by"] == "admin"
    leitor = make_user(admin, "leitor2", "leitor")
    e = leitor.get("/api/campus/locations").json()["locations"]["celular:a"]
    assert "updated_by" not in e and "recordings" not in e and e["lat"] == BIBLIOTECA["lat"]


def test_upload_nome_com_apostrofo_funciona(admin, campus, upload_sem_processar, tmp_path):
    dados = _video_curto(tmp_path / "v.mp4")
    r = admin.post("/api/upload/video", files={"file": ("pátio d'água <1>.mp4", dados, "video/mp4")},
                   data={"camera_id": "celular:patio", **{k: str(v) for k, v in BIBLIOTECA.items()}})
    assert r.status_code == 200, r.text
    nome = r.json()["location"]["recordings"][0]["file"]
    assert "'" not in nome and "<" not in nome


def test_upload_remove_arquivo_se_o_local_falhar(admin, campus, upload_sem_processar, tmp_path, monkeypatch):
    monkeypatch.setattr(campus_api, "MAX_LOCATIONS", 0)
    dados = _video_curto(tmp_path / "v.mp4")
    r = admin.post("/api/upload/video", files={"file": ("a.mp4", dados, "video/mp4")},
                   data={"camera_id": "celular:x", **{k: str(v) for k, v in BIBLIOTECA.items()}})
    assert r.status_code == 400
    assert list(upload_sem_processar.iterdir()) == []


def test_camera_id_aceita_nomes_reais_de_video(admin, campus):
    for cam in ("video:A001_1123339\u202fPM_C001.mov",          # nome padrão do iPhone/macOS (U+202F)
                "video:vídeo_pátio (2).mp4", "video:IMG~1+a,b#2.MOV", "celular:restaurante-estudantil"):
        assert admin.put("/api/campus/locations", json={"camera_id": cam, **BIBLIOTECA}).status_code == 200, cam



def test_upload_preserva_e_envia_observacao(admin, campus, upload_sem_processar, tmp_path):
    admin.put("/api/campus/locations", json={"camera_id": "celular:portaria", **BIBLIOTECA, "note": "portaria"})
    dados = _video_curto(tmp_path / "v.mp4")
    pos = {k: str(v) for k, v in BIBLIOTECA.items()}
    admin.post("/api/upload/video", files={"file": ("b.mp4", dados, "video/mp4")}, data={"camera_id": "celular:portaria", **pos})
    assert admin.get("/api/campus/locations").json()["locations"]["celular:portaria"]["note"] == "portaria"
    admin.post("/api/upload/video", files={"file": ("c.mp4", dados, "video/mp4")},
               data={"camera_id": "celular:portaria", "note": "lado do estacionamento", **pos})
    assert admin.get("/api/campus/locations").json()["locations"]["celular:portaria"]["note"] == "lado do estacionamento"


def test_taxa_por_hora_so_no_periodo_completo(admin, campus, monkeypatch):
    monkeypatch.setattr(campus_api, "video_seconds", lambda path: 3600.0)
    admin.put("/api/campus/locations", json={"camera_id": "video:A.mov", **BIBLIOTECA})
    db = campus()
    _det(db, "video:A.mov", "helmet_violation")
    db.commit()
    tudo = admin.get("/api/campus/hotspots").json()
    assert tudo["rate_available"] is True and tudo["hotspots"][0]["rate_per_hour"] == 1.0
    janela = admin.get("/api/campus/hotspots?hours=24").json()
    assert janela["rate_available"] is False and janela["hotspots"][0]["rate_per_hour"] is None
    assert janela["hotspots"][0]["violations"] == 1


# ── Local automático (GPS do vídeo ou nome do arquivo) ──────────────────────

@pytest.mark.parametrize("nome,predio", [
    ("eng_agronomica_03.mp4", "Prédio Pedagógico da Engenharia Agronômica"),
    ("predio_info_02.mp4", "Prédio Ped. Informática"),
    ("rest_estudantil_01.mp4", "Restaurante Estudantil"),
    ("Biblioteca 2.MOV", "Biblioteca Monteiro Lobato"),
    ("auditorio_01.mp4", None),          # não existe no mapa: fica sem local
    ("IMG_1234.MOV", None),
    ("sala_10.mp4", None),               # não é a "Sala de Músicas"
    ("fazenda_escola.mp4", None),        # não é a "Cooperativa Escolar"
    ("VID-20240501-WA0003.mp4", None),
])
def test_predio_pelo_nome_do_arquivo(nome, predio):
    achado = campus_api.place_from_name(nome)
    assert (achado or {}).get("place") == predio


def test_nome_agrupa_cortes_do_mesmo_lugar_mas_nao_nomes_genericos():
    assert campus_api.name_slug("eng_agronomica_03.mp4") == campus_api.name_slug("eng_agronomica_09.mp4") == "eng-agronomica"
    for a, b in [("IMG_1234.MOV", "IMG_1235.MOV"), ("PXL_20240501_103015123.mp4", "PXL_20240501_113015999.mp4"),
                 ("VID-20240501-WA0003.mp4", "VID-20240501-WA0004.mp4"), ("trim.ABC123.MOV", "trim.XYZ789.MOV")]:
        assert campus_api.name_slug(a) != campus_api.name_slug(b), a


def test_mesmo_predio_um_ponto_so_pelo_nome_ou_pelo_gps(tmp_path):
    v = tmp_path / "x.mov"
    v.write_bytes(b"-21.3509032-046.5271969+838/")                  # na rua do Prédio de Informática
    assert campus_api.detect_location(str(v), "IMG_9.MOV")["camera_id"] == \
        campus_api.detect_location(str(tmp_path / "nada.mp4"), "predio_info_01.mp4")["camera_id"] == "celular:predio-ped-informatica"


def test_auto_nao_move_ponto_ja_corrigido(admin, campus, upload_sem_processar, tmp_path):
    admin.put("/api/campus/locations", json={"camera_id": "celular:predio-ped-informatica", **BIBLIOTECA, "note": "ajustado à mão"})
    dados = _video_curto(tmp_path / "v.mp4")
    admin.post("/api/upload/video", files={"file": ("predio_info_03.mp4", dados, "video/mp4")}, data={"auto_location": "true"})
    loc = admin.get("/api/campus/locations").json()["locations"]["celular:predio-ped-informatica"]
    assert (loc["lat"], loc["lon"], loc["note"]) == (BIBLIOTECA["lat"], BIBLIOTECA["lon"], "ajustado à mão")
    assert [r["file"] for r in loc["recordings"]] == ["predio_info_03.mp4"]


def test_upload_reserva_e_libera_em_erro(admin, campus, upload_sem_processar, monkeypatch):
    import api.upload as upload_api
    r = admin.post("/api/upload/video", files={"file": ("a.mp4", b"0" * 100, "video/mp4")},
                   data={"lat": "-23.5", "lon": "-46.6"})                        # fora do campus: recusa
    assert r.status_code == 400 and upload_api._video_processing_state["running"] is False
    monkeypatch.setitem(upload_api._video_processing_state, "running", True)  # outro já processando
    r = admin.post("/api/upload/video", files={"file": ("a.mp4", b"0" * 100, "video/mp4")})
    assert r.status_code == 409


def test_leitor_nao_ve_nome_dos_videos_sem_local(admin, campus, upload_sem_processar, tmp_path):
    admin.post("/api/upload/video", files={"file": ("celular_do_fulano.mp4", _video_curto(tmp_path / "v.mp4"), "video/mp4")},
               data={"auto_location": "true"})
    leitor = make_user(admin, "leitor3", "leitor")
    pend = leitor.get("/api/campus/hotspots").json()["pending"]
    assert pend and "fulano" not in str(pend)


def test_gps_do_video_dentro_do_campus(tmp_path):
    v = tmp_path / "a.mov"
    v.write_bytes(b"\0" * 1000 + b"com.apple.quicktime.location.ISO6709\0\0-21.35132-046.52883+838.149/" + b"\0" * 1000)
    d = campus_api.detect_location(str(v), "a.mov")
    assert d["source"] == "gps" and (d["lat"], d["lon"]) == (-21.35132, -46.52883)
    longe = tmp_path / "b.mov"                                   # GPS de São Paulo: ignora
    longe.write_bytes(b"-23.55052-046.63331+760/" + b"\0" * 100)
    assert campus_api.video_gps(str(longe)) is None


def test_upload_automatico_pelo_nome_e_sem_local(admin, campus, upload_sem_processar, tmp_path):
    dados = _video_curto(tmp_path / "v.mp4")
    r = admin.post("/api/upload/video", files={"file": ("predio_info_02.mp4", dados, "video/mp4")},
                   data={"auto_location": "true"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["camera_id"] == "celular:predio-ped-informatica" and d["location_source"] == "nome"
    assert d["location"]["place"] == "Prédio Ped. Informática"
    # sem local conhecido: entra como pendente, fora do mapa, e aparece para marcar
    r = admin.post("/api/upload/video", files={"file": ("auditorio_01.mp4", dados, "video/mp4")},
                   data={"auto_location": "true"})
    assert r.json()["camera_id"] == "celular:auditorio" and r.json()["location_source"] is None
    db = campus()
    _det(db, "celular:auditorio", "helmet_violation"); _det(db, "celular:predio-ped-informatica", "seatbelt_violation")
    db.commit()
    h = admin.get("/api/campus/hotspots").json()
    assert [x["camera_id"] for x in h["hotspots"]] == ["celular:predio-ped-informatica"]
    assert h["pending"] == [{"camera_id": "celular:auditorio", "violations": 1, "videos": 1}]
    # marcar depois mantém os vídeos já enviados e tira da lista de pendentes
    admin.put("/api/campus/locations", json={"camera_id": "celular:auditorio", **BIBLIOTECA})
    h = admin.get("/api/campus/hotspots").json()
    assert h["pending"] == [] and {x["camera_id"] for x in h["hotspots"]} == {"celular:predio-ped-informatica", "celular:auditorio"}
    loc = admin.get("/api/campus/locations").json()["locations"]["celular:auditorio"]
    assert loc["recordings"][0]["file"] == "auditorio_01.mp4" and "pending" not in loc
    # novo corte do mesmo lugar, já marcado: soma no ponto
    admin.post("/api/upload/video", files={"file": ("auditorio_02.mp4", dados, "video/mp4")}, data={"auto_location": "true"})
    loc = admin.get("/api/campus/locations").json()["locations"]["celular:auditorio"]
    assert len(loc["recordings"]) == 2 and loc["lat"] == BIBLIOTECA["lat"]


def test_upload_automatico_leitor_nao_pode(admin, campus, upload_sem_processar, tmp_path):
    leitor = make_user(admin, "leitor2", "leitor")
    r = leitor.post("/api/upload/video", files={"file": ("predio_info_02.mp4", b"0" * 100, "video/mp4")},
                    data={"auto_location": "true"})
    assert r.status_code == 403


def test_cancelar_so_o_proprio_video(admin, campus, monkeypatch):
    import api.upload as upload_api
    monkeypatch.setitem(upload_api._video_processing_state, "running", True)
    monkeypatch.setitem(upload_api._video_processing_state, "filename", "de_outra_pessoa.mp4")
    assert admin.post("/api/upload/video/cancel?filename=meu.mp4").status_code == 409
    assert upload_api._video_processing_state["running"] is True
    assert admin.post("/api/upload/video/cancel?filename=de_outra_pessoa.mp4").json()["status"] == "cancelled"


def test_cancelado_durante_a_reserva_nao_comeca(admin, campus, upload_sem_processar, monkeypatch, tmp_path):
    import api.upload as upload_api
    real = campus_api.detect_location

    def cancela_no_meio(path, name):           # alguém aperta "cancelar" enquanto o arquivo é gravado
        upload_api._video_processing_state["running"] = False
        return real(path, name)
    monkeypatch.setattr(campus_api, "detect_location", cancela_no_meio)
    r = admin.post("/api/upload/video", files={"file": ("predio_info_01.mp4", _video_curto(tmp_path / "v.mp4"), "video/mp4")},
                   data={"auto_location": "true"})
    assert r.status_code == 409 and upload_api._video_processing_state["running"] is False
    assert list(upload_sem_processar.iterdir()) == []


def test_leitor_nao_recebe_pendentes_em_locations(admin, campus, upload_sem_processar, tmp_path):
    admin.post("/api/upload/video", files={"file": ("celular_do_fulano.mp4", _video_curto(tmp_path / "v.mp4"), "video/mp4")},
               data={"auto_location": "true"})
    leitor = make_user(admin, "leitor4", "leitor")
    assert "fulano" not in str(leitor.get("/api/campus/locations").json())


def test_video_enviado_roda_capacete_e_cinto(campus, monkeypatch, tmp_path):
    """Antes só o COCO rodava no vídeo enviado: nenhuma infração chegava ao mapa."""
    import api.upload as upload_api

    class Coco:
        session = True
        def detect(self, frame):
            return [{"label": "motorcycle", "category": "motorcycle", "confidence": 0.9, "bbox": [0.1, 0.1, 0.5, 0.9]}]
    monkeypatch.setattr(upload_api, "_get_coco_detector", lambda: Coco())
    monkeypatch.setattr(upload_api, "analyze_image", lambda frame, dets, **kw: (
        [{"label": "BikesNoHelmets", "category": "helmet_violation", "confidence": 0.8, "bbox": [0.2, 0.1, 0.3, 0.2],
          "source_model": "helmet"},
         {"label": "person_with_seatbelt", "category": "seatbelt_ok", "confidence": 0.8, "bbox": [0.6, 0.1, 0.7, 0.2],
          "source_model": "seatbelt"}], {"helmet": True, "seatbelt": True}))
    monkeypatch.setattr(upload_api, "SessionLocal", campus)
    monkeypatch.setattr(upload_api, "save_frame", lambda img, fid: str(tmp_path / f"{fid}.jpg"))
    monkeypatch.setattr(upload_api, "save_original", lambda img, path: None)
    _video_curto(tmp_path / "v.mp4", segundos=1, fps=10)
    upload_api._video_processing_state["running"] = True
    upload_api._process_video(str(tmp_path / "v.mp4"), "celular:teste", frame_skip=5)
    rows = campus().query(DetectionModel).filter_by(camera_id="celular:teste").all()
    cats = {(r.category, r.source_model) for r in rows}
    assert ("helmet_violation", "helmet") in cats and ("motorcycle", "coco_upload_video") in cats
    # mesma infração parada no mesmo lugar em todos os quadros: 1 ocorrência, não 1 por quadro
    assert sum(r.category == "helmet_violation" for r in rows) == 1
    assert sum(r.category == "motorcycle" for r in rows) == 2          # objetos seguem por quadro
    assert not any(r.category == "seatbelt_ok" for r in rows)          # "com cinto" não é objeto


def test_video_celular_ao_volante_vira_uma_suspeita_e_olha_quadros_pulados(campus, monkeypatch, tmp_path):
    import api.upload as upload_api
    from infrastructure.detectors.phone_video import VideoPhoneChecker, VideoPhoneParams
    car = {"label": "car", "category": "vehicle", "confidence": 0.9, "bbox": [0.1, 0.1, 0.9, 0.9]}

    class Coco:
        session = True
        def detect(self, frame):
            return [dict(car)]
    calls = []

    def infer(crop):                       # o celular só aparece na 3ª verificação
        calls.append(crop.shape)
        return [([2, 2, 6, 8], 0.5)] if len(calls) == 3 else []
    monkeypatch.setattr(upload_api, "_get_coco_detector", lambda: Coco())
    monkeypatch.setattr(upload_api, "analyze_image", lambda frame, dets, **kw: ([], {}))
    monkeypatch.setattr(upload_api, "_video_phone_checker",
                        lambda keep_s=0.6: VideoPhoneChecker(infer, VideoPhoneParams(check_dt=0, min_zone_px=0, keep_s=keep_s)))
    monkeypatch.setattr(upload_api, "SessionLocal", campus)
    monkeypatch.setattr(upload_api, "save_frame", lambda img, fid: str(tmp_path / f"{fid}.jpg"))
    monkeypatch.setattr(upload_api, "save_original", lambda img, path: None)
    _video_curto(tmp_path / "v.mp4", segundos=2, fps=10)
    upload_api._video_processing_state["running"] = True
    upload_api._process_video(str(tmp_path / "v.mp4"), "celular:cel", frame_skip=5)
    rows = campus().query(DetectionModel).filter_by(camera_id="celular:cel").all()
    phones = [r for r in rows if r.category == "phone_violation"]
    assert len(phones) == 1 and phones[0].source_model == "phone_video"
    assert len(calls) == 3                 # quadros 6, 7 e 8: entre os analisados (5 e 10), não só neles
    assert sum(r.label == "car" for r in rows) == 4      # quadros 5, 10, 15, 20: o extra (8) grava só a suspeita


def test_ocorrencia_repetida_vs_nova():
    import api.upload as upload_api
    rec = []
    assert not upload_api._repeat_violation(rec, "helmet_violation", [0.1, 0.1, 0.2, 0.3], 0.0)
    assert upload_api._repeat_violation(rec, "helmet_violation", [0.15, 0.1, 0.25, 0.3], 0.4)   # andou um pouco
    assert not upload_api._repeat_violation(rec, "helmet_violation", [0.7, 0.1, 0.8, 0.3], 0.5)  # outra pessoa
    assert not upload_api._repeat_violation(rec, "seatbelt_violation", [0.15, 0.1, 0.25, 0.3], 0.5)
    assert not upload_api._repeat_violation(rec, "helmet_violation", [0.15, 0.1, 0.25, 0.3], 3.5)  # passou de 2 s
    rec = []                                                    # piloto e garupa lado a lado, mesmo quadro
    assert not upload_api._repeat_violation(rec, "helmet_violation", [0.40, 0.1, 0.46, 0.2], 9.0)
    assert not upload_api._repeat_violation(rec, "helmet_violation", [0.47, 0.1, 0.53, 0.2], 9.0)


def test_video_segue_so_com_objetos_se_especialista_falha(campus, monkeypatch, tmp_path):
    import api.upload as upload_api

    class Coco:
        session = True
        def detect(self, frame):
            return [{"label": "motorcycle", "category": "motorcycle", "confidence": 0.9, "bbox": [0.1, 0.1, 0.5, 0.9]}]

    def quebra(frame, dets, **kw):
        raise RuntimeError("modelo corrompido")
    monkeypatch.setattr(upload_api, "_get_coco_detector", lambda: Coco())
    monkeypatch.setattr(upload_api, "analyze_image", quebra)
    monkeypatch.setattr(upload_api, "SessionLocal", campus)
    monkeypatch.setattr(upload_api, "save_frame", lambda img, fid: str(tmp_path / f"{fid}.jpg"))
    monkeypatch.setattr(upload_api, "save_original", lambda img, path: None)
    _video_curto(tmp_path / "v.mp4", segundos=1, fps=10)
    upload_api._video_processing_state["running"] = True
    upload_api._process_video(str(tmp_path / "v.mp4"), "celular:quebra", frame_skip=5)
    rows = campus().query(DetectionModel).filter_by(camera_id="celular:quebra").all()
    assert rows and {r.category for r in rows} == {"motorcycle"}


def test_nome_livre_do_local_e_observacao_chegam_ao_mapa(admin, campus):
    # local fora da lista de prédios (ex.: Auditório): o nome é texto livre e vai para os pontos quentes
    r = admin.put("/api/campus/locations", json={"camera_id": "celular:auditorio", "lat": -21.35179, "lon": -46.52906,
                                                 "place": "Auditório", "note": "perto do Pavilhão"})
    assert r.status_code == 200, r.text
    db = campus(); _det(db, "celular:auditorio", "helmet_violation"); db.commit(); db.close()
    (h,) = [h for h in admin.get("/api/campus/hotspots").json()["hotspots"] if h["camera_id"] == "celular:auditorio"]
    assert (h["place"], h["note"], h["violations"]) == ("Auditório", "perto do Pavilhão", 1)
    assert admin.put("/api/campus/locations", json={"camera_id": "celular:auditorio", "lat": -21.35179, "lon": -46.52906,
                                                    "place": "<b>x</b>"}).status_code == 422


def test_mapa_tem_campo_de_nome_e_usa_a_observacao_sem_nome():
    import re
    html = open(os.path.join(os.path.dirname(__file__), "../../services/inference-service/static/index.html"),
                encoding="utf-8").read()
    assert 'id="cp-name"' in html and "getElementById('cp-name').value.trim() ||" in html
    # nenhum rótulo de ponto cai em "sem nome" sem antes tentar a observação
    assert re.findall(r"\b(h0|h|top)\.place \|\| ", html) == []
    assert html.count("ptName(h, 'Ponto sem nome')") == 2 and html.count("ptName(top, 'ponto sem nome')") == 2
    assert "!/^Local detectado/.test(h.note)" in html            # texto automático do GPS não vira nome
    assert "getElementById('cp-name').addEventListener('input'" in html   # digitar desliga o preenchimento automático


def test_cinto_repetido_conta_uma_vez_pelo_carro():
    import api.upload as upload_api
    R, W = upload_api._repeat_violation, upload_api.SEATBELT_REPEAT_S
    car1, car2 = [0.20, 0.20, 0.60, 0.70], [0.22, 0.21, 0.63, 0.72]
    assert upload_api._enclosing_vehicle([0.25, 0.25, 0.28, 0.30], [{"label": "car", "bbox": car1}]) == car1
    assert upload_api._enclosing_vehicle([0.9, 0.9, 0.95, 0.95], [{"label": "car", "bbox": car1}]) is None
    # motorista some e volta no para-brisa (caixa pula), mas o carro é o mesmo
    rec: list = []
    assert not R(rec, "seatbelt_violation", [0.25, 0.25, 0.28, 0.30], 2.0, W, car1)
    assert R(rec, "seatbelt_violation", [0.45, 0.30, 0.48, 0.36], 5.5, W, car2)
    assert not R(rec, "seatbelt_violation", [0.45, 0.30, 0.48, 0.36], 5.5 + W + 0.1, W, car2)   # passou a janela


def test_cinto_dois_carros_lado_a_lado_sao_duas_ocorrencias():
    import api.upload as upload_api
    R, W = upload_api._repeat_violation, upload_api.SEATBELT_REPEAT_S
    a, b = [0.10, 0.40, 0.35, 0.60], [0.30, 0.42, 0.55, 0.62]     # leve sobreposição de perspectiva
    rec: list = []
    assert not R(rec, "seatbelt_violation", [0.15, 0.43, 0.18, 0.47], 1.0, W, a)
    assert not R(rec, "seatbelt_violation", [0.36, 0.45, 0.39, 0.49], 2.0, W, b)


def test_cinto_carro_piscando_no_detector_continua_uma_ocorrencia():
    import api.upload as upload_api
    R, W = upload_api._repeat_violation, upload_api.SEATBELT_REPEAT_S
    car, drv = [0.20, 0.20, 0.60, 0.70], [0.30, 0.28, 0.34, 0.34]
    rec: list = []
    novos = [not R(rec, "seatbelt_violation", drv, t, W if c else None, car if c else None)
             for t, c in ((0.0, True), (0.5, False), (1.0, True), (1.5, False), (2.0, True))]
    assert sum(novos) == 1
    # capacete continua com a janela curta e não se mistura com o cinto
    assert not R(rec, "helmet_violation", drv, 20.0)
    assert not R(rec, "helmet_violation", drv, 23.0)


def test_detecao_ja_validada_abre_por_id_e_visitante_nao_ve(admin, campus):
    db = campus(); _det(db, "celular:x", "helmet_violation", ok=False); db.commit()
    did = db.query(DetectionModel).filter_by(camera_id="celular:x").first().id; db.close()
    r = admin.get(f"/api/detections/{did}")
    assert r.status_code == 200 and r.json()["id"] == did and r.json()["is_correct"] is False
    assert admin.get("/api/detections/nao-existe").status_code == 404
    assert admin.get("/api/detections/review-queue?limit=5").status_code == 200   # rota fixa não é engolida
    vis = make_user(admin, "visit9", "visitante")
    assert vis.get(f"/api/detections/{did}").status_code in (401, 403)


def test_validacao_mantem_marcadas_para_voltar_e_abre_validada_sem_limite_invalido():
    html = open(os.path.join(os.path.dirname(__file__), "..", "..", "services", "inference-service",
                             "static", "index.html"), encoding="utf-8").read()
    sub = html[html.index("async function submitReview("):html.index("async function resetDatabase(")]
    assert "reviewItems.splice(" not in sub and "it.is_correct = d.is_correct" in sub
    load = html[html.index("async function loadReviewQueue("):html.index("async function openReviewById(")]
    assert "fetch(`/api/detections?limit=500" not in load and "/api/detections/${encodeURIComponent(firstId)}" in load


def test_remarcar_apaga_a_amostra_anterior_da_validacao(admin, campus, monkeypatch, tmp_path):
    from core.settings import settings as st
    monkeypatch.setattr(st, "_REPO_ROOT", str(tmp_path), raising=False)
    frame = tmp_path / "f.jpg"; frame.write_bytes(b"\xff\xd8\xff\xd9")
    db = campus()
    db.add(DetectionModel(label="BikesNoHelmets", category="helmet_violation", confidence=0.9, bbox=[0.1, 0.1, 0.2, 0.2],
                          camera_id="celular:y", frame_path=str(frame), timestamp=datetime.utcnow()))
    db.commit(); did = db.query(DetectionModel).filter_by(camera_id="celular:y").first().id; db.close()
    assert admin.post(f"/api/detections/{did}/feedback", json={"is_correct": True}).status_code == 200
    assert admin.post(f"/api/detections/{did}/feedback",
                      json={"is_correct": False, "corrected_category": "motorcycle"}).status_code == 200
    base = tmp_path / "models_local" / "validation"
    jsons = sorted(p.relative_to(base).as_posix() for p in base.rglob(f"{did}.json"))
    imgs = list(base.rglob(f"images/{did}.*"))
    assert jsons == [f"motorcycle/incorreto/{did}.json"] and len(imgs) == 1


def test_banca_mostra_so_o_trabalho_e_a_camera():
    html = open(os.path.join(os.path.dirname(__file__), "..", "..", "services", "inference-service",
                             "static", "index.html"), encoding="utf-8").read()
    # apresentação com roteiro: cada passo leva a um cartão que existe
    assert 'id="banca-intro"' in html and 'id="banca-cam-head"' in html
    import re
    for alvo in re.findall(r'class="bi-step" data-go="([a-z-]+)"', html):
        assert f'id="{alvo}"' in html
    # o resto (operação, registros, limpar dados, configuração do local) fica fora da banca
    regra = html[html.index("Banca: só o trabalho"):html.index("na banca não há")]
    for sel in ("#stats-grid", "#analytics-grid", "#benchmark-card", "#records-card", "#btn-reset-db",
                "#global-cam-filter", ".preset-bar", "#lv-zones"):
        assert sel in regra
    assert "#live-card" in html and "#upload-card" in html   # câmera ao vivo e envio de mídia continuam
    # ordem do HTML = ordem da banca (Tab e leitor de tela seguem a tela)
    pos = [html.index(f'id="{i}"') for i in ("banca-intro", "campus-card", "model-metrics-card", "sci-report-card",
                                              "banca-cam-head", "live-card", "upload-card")]
    assert pos == sorted(pos)
    # leitor não vê botões que dariam 403
    for b in ('id="btn-start"', 'id="btn-process-image"', 'id="btn-process-video"'):
        tag = html[html.rindex("<button", 0, html.index(b)):html.index(b)]
        assert "op-write" in tag
