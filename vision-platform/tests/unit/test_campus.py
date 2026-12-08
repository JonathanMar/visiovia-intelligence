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
