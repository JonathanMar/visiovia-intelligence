"""
campus.py — Mapa do IFSULDEMINAS Campus Muzambinho: local de cada gravação e pontos quentes.

Fluxo: a pessoa grava com o celular em vários pontos do campus, sobe o vídeo (aba Vídeo ou
pasta videos_local) e marca no mapa onde gravou. O local fica salvo por camera_id em
validacao/locais_campus.json; as detecções já carregam o camera_id, então os pontos quentes
são a contagem de infrações por local, normalizada pelas horas gravadas ali.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from core.auth_middleware import current_user
from core.input_safety import clean_text
from core.settings import settings
from infrastructure.auth_service import audit
from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/campus", tags=["campus"])

GEOJSON_PATH = Path(__file__).resolve().parents[1] / "static" / "campus_muzambinho.geojson"
# Área aceita para um local: o campus com folga (inclui a BR-146 na entrada)
LAT_RANGE = (-21.3600, -21.3410)
LON_RANGE = (-46.5400, -46.5100)



def is_violation(category: Optional[str]) -> bool:
    """Infrações têm categoria '<tipo>_violation'; o resto é contagem de objetos (vehicle, person...)."""
    return bool(category) and category.endswith("_violation")

_lock = threading.Lock()
_duration_cache: dict[tuple[str, float], float] = {}


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _path() -> Path:
    return Path(settings.CAMPUS_LOCATIONS_PATH)


def load_locations() -> dict:
    p = _path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logger.warning("[CAMPUS] %s ilegível (%s); ignorado", p.name, e)
        return {}


def _save_locations(data: dict) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def check_point(lat: float, lon: float) -> None:
    if not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]):
        raise HTTPException(status_code=400, detail="O ponto precisa estar dentro do Campus Muzambinho.")


def set_location(camera_id: str, lat: float, lon: float, place: Optional[str], note: Optional[str],
                 username: Optional[str], recording: Optional[dict] = None) -> dict:
    """Grava (ou atualiza) o local de uma câmera; usado pela API e pelo upload de vídeo."""
    check_point(lat, lon)
    with _lock:
        data = load_locations()
        prev = data.get(camera_id) or {}
        recs = list(prev.get("recordings") or [])
        if recording:
            recs = [r for r in recs if r.get("file") != recording.get("file")] + [recording]
        entry = {
            "lat": round(lat, 7), "lon": round(lon, 7),
            "place": place or None, "note": note or None,
            "source": "celular",
            "updated_by": username, "updated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "recordings": recs,
        }
        data[camera_id] = entry
        _save_locations(data)
    return entry


def video_seconds(path: str) -> Optional[float]:
    """Duração do vídeo (cacheada por caminho+mtime)."""
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return None
    if key in _duration_cache:
        return _duration_cache[key]
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        frames, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        secs = round(frames / fps, 1) if fps and fps > 0 and frames > 0 else None
    except Exception:
        secs = None
    _duration_cache[key] = secs
    return secs


def _recorded_seconds(camera_id: str, entry: dict) -> Optional[float]:
    total = sum(float(r.get("seconds") or 0) for r in entry.get("recordings") or [])
    if camera_id.startswith("video:"):
        secs = video_seconds(os.path.join(settings.VIDEOS_DIR, camera_id[len("video:"):]))
        if secs:
            total = max(total, secs)
    return round(total, 1) if total else None


# ── Rotas ────────────────────────────────────────────────────────────────────

@router.get("/map")
def campus_map():
    """GeoJSON do campus (prédios com altura, vias, quadras), extraído do OpenStreetMap."""
    try:
        return json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(status_code=500, detail="Mapa do campus indisponível.")


@router.get("/places")
def campus_places():
    """Pontos de referência para escolher o local: prédios e áreas com nome, com o centro de cada um."""
    fc = campus_map()
    places = [
        {"id": str(f["id"]), "name": f["properties"]["name"], "kind": f["properties"]["kind"],
         "lon": f["properties"]["center"][0], "lat": f["properties"]["center"][1]}
        for f in fc["features"]
        if f["properties"].get("campus") and f["properties"].get("name") and f["properties"].get("center")
    ]
    return {"places": sorted(places, key=lambda p: p["name"].lower()), "center": fc["metadata"]["center"]}


@router.get("/locations")
def list_locations():
    return {"locations": load_locations()}


class LocationRequest(BaseModel):
    camera_id: str = Field(..., min_length=1, max_length=100)
    lat: float
    lon: float
    place: Optional[str] = Field(default=None, max_length=120)
    note: Optional[str] = Field(default=None, max_length=300)


@router.put("/locations")
def put_location(req: LocationRequest, request: Request, db: Session = Depends(get_db)):
    camera_id = clean_text(req.camera_id, "camera_id", 100)
    if not camera_id:
        raise HTTPException(status_code=400, detail="camera_id obrigatório.")
    user = (current_user(request) or {}).get("username")
    entry = set_location(camera_id, req.lat, req.lon, clean_text(req.place, "place", 120) if req.place else None,
                         clean_text(req.note, "note", 300) if req.note else None, user)
    audit(db, user, "campus_location", {"camera_id": camera_id, "place": entry["place"],
                                         "lat": entry["lat"], "lon": entry["lon"]},
          ip=request.client.host if request.client else None)
    return {"camera_id": camera_id, "location": entry}


@router.delete("/locations")
def delete_location(request: Request, camera_id: str = Query(..., max_length=100), db: Session = Depends(get_db)):
    with _lock:
        data = load_locations()
        if camera_id not in data:
            raise HTTPException(status_code=404, detail="Câmera sem local marcado.")
        data.pop(camera_id)
        _save_locations(data)
    user = (current_user(request) or {}).get("username")
    audit(db, user, "campus_location_removed", {"camera_id": camera_id},
          ip=request.client.host if request.client else None)
    return {"removed": camera_id}


@router.get("/hotspots")
def hotspots(hours: Optional[int] = Query(default=None, ge=1, le=24 * 365),
             category: Optional[str] = Query(default=None, max_length=60),
             db: Session = Depends(get_db)):
    """Infrações por local marcado no mapa.

    Descarta o que a validação humana marcou como errado (is_correct = False). `rate_per_hour`
    usa as horas gravadas no local (duração dos vídeos), para comparar pontos com tempos diferentes.
    """
    locs = load_locations()
    if not locs:
        return {"hotspots": [], "categories": [], "totals": {"locations": 0, "violations": 0, "hours": 0}}

    q = (db.query(DetectionModel.camera_id, DetectionModel.category, func.count(DetectionModel.id),
                  func.min(DetectionModel.timestamp), func.max(DetectionModel.timestamp))
         .filter(DetectionModel.camera_id.in_(list(locs)))
         .filter((DetectionModel.is_correct.is_(None)) | (DetectionModel.is_correct.is_(True))))
    if hours:
        q = q.filter(DetectionModel.timestamp >= datetime.utcnow() - timedelta(hours=hours))
    rows = q.group_by(DetectionModel.camera_id, DetectionModel.category).all()

    per: dict[str, dict] = {}
    all_cats: set[str] = set()
    for cam, cat, n, first, last in rows:
        cat = cat or "outros"
        p = per.setdefault(cam, {"by_category": {}, "first": first, "last": last})
        p["by_category"][cat] = p["by_category"].get(cat, 0) + int(n)
        p["first"] = min(p["first"], first) if first and p["first"] else (p["first"] or first)
        p["last"] = max(p["last"], last) if last and p["last"] else (p["last"] or last)
        if is_violation(cat):
            all_cats.add(cat)

    out = []
    tot_v, tot_h = 0, 0.0
    for cam, loc in locs.items():
        p = per.get(cam, {"by_category": {}, "first": None, "last": None})
        viol = {c: n for c, n in p["by_category"].items() if is_violation(c)}
        objects = {c: n for c, n in p["by_category"].items() if not is_violation(c)}
        v = viol.get(category, 0) if category else sum(viol.values())
        secs = _recorded_seconds(cam, loc)
        hrs = secs / 3600 if secs else None
        tot_v += v
        tot_h += hrs or 0
        out.append({
            "camera_id": cam, "lat": loc["lat"], "lon": loc["lon"], "place": loc.get("place"),
            "note": loc.get("note"), "violations": v, "violations_by_type": viol, "objects": objects,
            "recorded_hours": round(hrs, 2) if hrs else None,
            "rate_per_hour": round(v / hrs, 1) if hrs else None,
            "first": p["first"].isoformat() + "Z" if p["first"] else None,
            "last": p["last"].isoformat() + "Z" if p["last"] else None,
        })
    out.sort(key=lambda h: h["violations"], reverse=True)
    return {"hotspots": out, "categories": sorted(all_cats),
            "totals": {"locations": len(out), "violations": tot_v, "hours": round(tot_h, 2)}}
