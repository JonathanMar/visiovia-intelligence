"""Câmeras públicas com regras padrão (PARE, proibido seguir em frente, faixa) e regra de foto parada."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_auth import admin, db_factory, new_client  # noqa: E402,F401

import api.demo as demo_api  # noqa: E402
import api.live as live  # noqa: E402
from core.settings import settings  # noqa: E402
from domain.zone_rules import MOTO_OVERLOAD, RuleLine, Zone, still_image_rules  # noqa: E402


@pytest.fixture(autouse=True)
def _estado(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "ZONES_PATH", str(tmp_path / "zonas.json"))   # sem zonas salvas
    for k, v in {"running": False, "camera_id": None, "started_by_role": None, "thread": None}.items():
        monkeypatch.setitem(live._live_state, k, v)

    class FakeThread:
        def __init__(self, *a, **kw):
            pass

        def start(self):
            pass

        def is_alive(self):
            return False

    monkeypatch.setattr(live.threading, "Thread", FakeThread)
    yield
    live._live_state["running"] = False


def test_regras_padrao_sao_validas():
    for cid, cam in live.PUBLIC_CAMERAS.items():
        if cam.get("line"):
            assert len(cam["line"]) == 4 and all(0 <= v <= 1 for v in cam["line"]), cid
        rules = cam.get("rules") or {}
        [Zone.from_dict(z) for z in rules.get("zones", [])]
        [RuleLine.from_dict(ln) for ln in rules.get("lines", [])]


def test_cameras_sem_movimento_foram_retiradas():
    ids = set(live.PUBLIC_CAMERAS)
    assert not ids & {"br101_saojose", "campus_oxford_broad_st", "campus_ohio", "campus_tampa_sykes",
                      "campus_uw_red_square"}
    kinds = {ln["kind"] for c in live.PUBLIC_CAMERAS.values() for ln in (c.get("rules") or {}).get("lines", [])}
    assert {"stop", "forbidden"} <= kinds   # há câmera com PARE e com movimento proibido


def test_itajai_usa_linha_vertical(admin):
    live._live_state["line_coords"] = [0.0, 0.5, 1.0, 0.5]
    assert admin.post("/api/live/start", params={"camera_id": "br101_itajai"}).status_code == 200
    x1, _, x2, _ = live._live_state["line_coords"]
    assert x1 == x2


def test_camera_publica_carrega_regras_e_nao_herda_as_anteriores(admin):
    live._live_state["zones"] = [{"name": "z", "kind": "no_parking", "points": [[0, 0], [1, 0], [1, 1]]}]
    live._live_state["rule_lines"] = [{"name": "x", "kind": "stop", "points": [[0, 0], [1, 1]]}]
    assert admin.post("/api/live/start", params={"camera_id": "itaocara_rotatoria"}).status_code == 200
    assert live._live_state["zones"] == []
    assert [ln["kind"] for ln in live._live_state["rule_lines"]] == ["stop"]
    assert live._live_state["rule_lines"][0]["name"] == "PARE"

    admin.post("/api/live/stop")
    live._live_state["running"] = False
    assert admin.post("/api/live/start", params={"camera_id": "santafe_rotatoria"}).status_code == 200
    assert live._live_state["zones"] == [] and live._live_state["rule_lines"] == []


def test_zonas_salvas_tem_precedencia(admin):
    live._save_zones_file("tubarao_cruzamento", [], {}, [])
    assert admin.post("/api/live/start", params={"camera_id": "tubarao_cruzamento"}).status_code == 200
    assert live._live_state["zones"] == [] and live._live_state["rule_lines"] == []


def _det(label, bbox, conf=0.9):
    return {"label": label, "category": label, "bbox": bbox, "confidence": conf}


def test_foto_moto_com_tres_pessoas():
    moto = _det("motorcycle", [0.30, 0.40, 0.70, 0.90])
    pessoas = [_det("person", [0.32 + 0.1 * i, 0.20, 0.45 + 0.1 * i, 0.85]) for i in range(3)]
    out = still_image_rules([moto] + pessoas)
    assert len(out) == 1 and out[0]["category"] == MOTO_OVERLOAD and out[0]["ocupantes"] == 3
    assert still_image_rules([moto] + pessoas[:2]) == []                  # piloto + garupa é permitido
    longe = _det("motorcycle", [0.30, 0.40, 0.34, 0.44])                  # moto pequena demais: não decide
    assert still_image_rules([longe] + pessoas) == []


def test_exemplos_de_outras_infracoes():
    outras = [s for s in demo_api.SAMPLES if s[2] == "outras"]
    assert len(outras) >= 3
    assert demo_api.SUMMARY[MOTO_OVERLOAD] == "moto com 3 ou mais pessoas"


def test_regras_da_camera_publica_nao_vao_para_o_video_da_equipe(admin, monkeypatch, tmp_path):
    """Visitante abre uma câmera com regras; a sessão seguinte da equipe (vídeo) volta à config dela."""
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "a.mp4").write_bytes(b"x")
    monkeypatch.setattr(settings, "VIDEOS_DIR", str(tmp_path / "videos"))
    equipe = {"line_coords": [0.1, 0.3, 0.9, 0.3], "rule_lines": [],
              "zones": [{"name": "eq", "kind": "no_parking", "points": [[0, 0], [1, 0], [1, 1]]}]}
    live._live_state.update({**equipe, "cfg_is_public": False})
    live._live_state.pop("team_cfg", None)

    v = new_client()
    assert v.get("/demo", follow_redirects=False).status_code == 303
    assert v.post("/api/live/start", params={"camera_id": "tubarao_cruzamento"}).status_code == 200
    assert [z["name"] for z in live._public_sessions["tubarao_cruzamento"]["zones"]] == ["faixa esquerda", "faixa direita"]
    assert [z["name"] for z in live._live_state["zones"]] == ["eq"]     # a sessão da equipe não muda
    v.post("/api/live/stop")
    live._public_sessions.clear(); live._visitor_cam.clear()

    assert admin.post("/api/live/start", params={"camera_id": "video:a.mp4"}).status_code == 200
    assert live._live_state["line_coords"] == equipe["line_coords"]
    assert [z["name"] for z in live._live_state["zones"]] == ["eq"]
    assert live._live_state["rule_lines"] == []


def test_regras_padrao_nao_sao_compartilhadas(admin):
    assert admin.post("/api/live/start", params={"camera_id": "itaocara_rotatoria"}).status_code == 200
    live._live_state["rule_lines"][0]["name"] = "alterada"
    assert live.PUBLIC_CAMERAS["itaocara_rotatoria"]["rules"]["lines"][0]["name"] == "PARE"


def test_cameras_urbanas_nao_estimam_velocidade():
    for cid in ("tubarao_cruzamento", "itaocara_rotatoria", "natal_prudente", "santafe_rotatoria"):
        assert live.PUBLIC_CAMERAS[cid]["speed"] is False
