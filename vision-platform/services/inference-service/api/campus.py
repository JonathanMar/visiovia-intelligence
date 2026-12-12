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
import math
import os
import re
import stat
import threading
import unicodedata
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

MAX_LOCATIONS = 500
MAX_RECORDINGS = 200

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


def check_camera_id(camera_id: Optional[str]) -> str:
    """Mesmas regras dos outros textos (sem marcação nem controles) e sem caminho: "video:<arquivo>"
    aponta direto para VIDEOS_DIR. Aceita nomes reais de celular (U+202F do iPhone, ~ + , #)."""
    camera_id = clean_text(camera_id, "camera_id", 100) or ""
    if not camera_id or "/" in camera_id or ".." in camera_id:
        raise HTTPException(status_code=422, detail="Câmera/vídeo inválido: informe um nome sem barras (/) e sem '..'.")
    return camera_id


def check_point(lat: float, lon: float) -> None:
    if not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]):
        raise HTTPException(status_code=400, detail="O ponto precisa estar dentro do Campus Muzambinho.")


def set_location(camera_id: str, lat: float, lon: float, place: Optional[str], note: Optional[str],
                 username: Optional[str], recording: Optional[dict] = None, keep_note: bool = False) -> dict:
    """Grava (ou atualiza) o local de uma câmera; usado pela API e pelo upload de vídeo."""
    camera_id = check_camera_id(camera_id)
    check_point(lat, lon)
    with _lock:
        data = load_locations()
        if camera_id not in data and len(data) >= MAX_LOCATIONS:
            raise HTTPException(status_code=400, detail=f"Limite de {MAX_LOCATIONS} locais no mapa atingido.")
        prev = data.get(camera_id) or {}
        recs = list(prev.get("recordings") or [])
        if recording:
            recs = ([r for r in recs if r.get("file") != recording.get("file")] + [recording])[-MAX_RECORDINGS:]
        entry = {
            "lat": round(lat, 7), "lon": round(lon, 7),
            "place": place or None,
            "note": (note or None) if (note or not keep_note) else prev.get("note"),
            "source": "celular",
            "updated_by": username, "updated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "recordings": recs,
        }
        data[camera_id] = entry
        _save_locations(data)
    return entry


def video_seconds(path: str) -> Optional[float]:
    """Duração do vídeo (cacheada por caminho+mtime). Só arquivos regulares: FIFO/TTY travariam o cv2."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    key = (path, st.st_mtime)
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
    if len(_duration_cache) > 2000:
        _duration_cache.clear()
    _duration_cache[key] = secs
    return secs


def _recorded_seconds(camera_id: str, entry: dict) -> Optional[float]:
    total = sum(float(r.get("seconds") or 0) for r in entry.get("recordings") or [])
    if camera_id.startswith("video:"):
        base = Path(settings.VIDEOS_DIR).resolve()
        p = (base / camera_id[len("video:"):]).resolve()
        secs = video_seconds(str(p)) if p.parent == base else None
        if secs:
            total = max(total, secs)
    return round(total, 1) if total else None


# ── Local automático (GPS do vídeo ou nome do arquivo) ───────────────────────

_ISO6709 = re.compile(rb"([+-]\d{1,2}\.\d{3,})([+-]\d{1,3}\.\d{3,})")
_GPS_SCAN_BYTES = 8 * 1024 * 1024
# palavras dos nomes de arquivo que não dizem o local
_NAME_STOP = {"video", "videos", "campus", "img", "mov", "vid", "gravacao", "celular", "predio", "pedagogico",
              "teste", "corte", "cortado", "copia", "final", "pm", "am", "de", "da", "do", "das", "dos", "at",
              # prefixos de câmera e de aplicativo: não dizem o local
              "pxl", "wa", "whatsapp", "inshot", "trim", "screen", "recording", "gravacao", "mvi", "dji", "gopr",
              "dsc", "capcut", "signal", "telegram", "movie", "clip", "edit", "editado",
              # palavras comuns que casariam com prédios por engano
              "sala", "escola", "fazenda", "frente", "lado", "bloco", "rua", "entrada", "saida"}
_NAME_ALIAS = {"info": "informatica", "rest": "restaurante", "eng": "engenharia", "adm": "administrativo",
               "admin": "administrativo", "biblio": "biblioteca", "vet": "veterinaria", "bio": "biologia",
               "agro": "agronomica", "ru": "restaurante"}


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def name_slug(filename: str) -> str:
    """'eng_agronomica_03.mp4' -> 'eng-agronomica' (sem o número do corte)."""
    full = _norm(Path(filename or "").stem)
    stem = re.sub(r"(\s*\d+)+$", "", full).strip()
    # só agrupa os cortes ("_01", "_02") quando sobra uma palavra que diz o lugar; "IMG_1234",
    # "PXL_20240501_103015", "VID-20240501-WA0003": nome genérico, cada arquivo é um ponto
    if not [t for t in stem.split() if len(t) >= 3 and t not in _NAME_STOP and not any(c.isdigit() for c in t)]:
        stem = full
    return re.sub(r"\s+", "-", stem)[:40]


def place_slug(place: str) -> str:
    """Mesmo slug do navegador (slug() no index.html): um prédio é um ponto só, venha de onde vier."""
    return re.sub(r"\s+", "-", _norm(place)).strip("-")[:40]


def video_gps(path: str) -> Optional[tuple[float, float]]:
    """Lat/lon gravados pelo celular (QuickTime/MP4, formato ISO 6709), procurados no começo e no fim
    do arquivo (o átomo moov pode estar em qualquer ponta). Só aceita ponto dentro do campus."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(_GPS_SCAN_BYTES)
            tail = b""
            if size > _GPS_SCAN_BYTES:
                f.seek(max(_GPS_SCAN_BYTES, size - _GPS_SCAN_BYTES))
                tail = f.read()
    except OSError:
        return None
    for m in _ISO6709.finditer(head + b"\0" + tail):
        lat, lon = float(m.group(1)), float(m.group(2))
        if LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]:
            return lat, lon
    return None


_geo_cache: dict = {}


def _geo_features() -> list[dict]:
    try:
        mtime = GEOJSON_PATH.stat().st_mtime
        if _geo_cache.get("mtime") != mtime:
            _geo_cache.update(mtime=mtime, features=json.loads(GEOJSON_PATH.read_text(encoding="utf-8")).get("features", []))
        return _geo_cache["features"]
    except (OSError, ValueError):
        return []


def place_from_name(filename: str) -> Optional[dict]:
    """Prédio do campus citado no nome do arquivo ('predio_info_02' -> Prédio Ped. Informática).
    Cada palavra do nome (com apelidos: info, rest, eng...) precisa ser início de uma palavra do prédio;
    vence o prédio com mais palavras em comum; empate ou nada em comum: None."""
    raw = [t for t in _norm(Path(filename or "").stem).split() if t not in _NAME_STOP]
    tokens = [(_NAME_ALIAS[t], True) if t in _NAME_ALIAS else (t, False) for t in raw]
    tokens = [(t, a) for t, a in tokens if len(t) >= 3 and not any(c.isdigit() for c in t) and t not in _NAME_STOP]
    if not tokens:
        return None
    scored = []
    for f in _geo_features():
        pr = f.get("properties") or {}
        if not (pr.get("campus") and pr.get("name") and pr.get("center")):
            continue
        words = _norm(pr["name"]).split()
        # palavra inteira, apelido, ou início de palavra com 5+ letras ("informat" -> informática)
        score = sum(1 for t, alias in tokens
                    if any(w == t or (w.startswith(t) and (alias or len(t) >= 5)) for w in words))
        if score:
            scored.append((score, pr["name"], pr["center"]))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None
    _, name, (lon, lat) = scored[0]
    return {"place": name, "lat": lat, "lon": lon}


def road_point(lat: float, lon: float, max_m: float = 60.0) -> tuple[float, float]:
    """Ponto da rua mais próxima (as gravações são feitas da rua, não de dentro do prédio)."""
    best, bd = (lat, lon), max_m
    kx, ky = 111_320 * math.cos(math.radians(lat)), 110_574
    for f in _geo_features():
        if (f.get("properties") or {}).get("kind") != "road" or f["geometry"]["type"] != "LineString":
            continue
        pts = f["geometry"]["coordinates"]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            dx, dy = (bx - ax) * kx, (by - ay) * ky
            px, py = (lon - ax) * kx, (lat - ay) * ky
            L = dx * dx + dy * dy
            t = max(0.0, min(1.0, (px * dx + py * dy) / L)) if L else 0.0
            d = math.hypot(px - t * dx, py - t * dy)
            if d < bd:
                bd, best = d, (ay + t * (by - ay), ax + t * (bx - ax))
    return round(best[0], 7), round(best[1], 7)


def nearest_place(lat: float, lon: float, max_m: float = 80.0) -> Optional[str]:
    best, bd = None, max_m
    for f in _geo_features():
        pr = f.get("properties") or {}
        if pr.get("campus") and pr.get("name") and pr.get("center"):
            d = math.hypot((pr["center"][0] - lon) * 103_900, (pr["center"][1] - lat) * 110_574)
            if d < bd:
                bd, best = d, pr["name"]
    return best


def detect_location(path: str, filename: str) -> dict:
    """Local de um vídeo enviado: 1º o GPS gravado pelo celular, 2º o prédio citado no nome do arquivo.
    Devolve sempre um camera_id ('celular:<nome>', que agrupa os cortes do mesmo lugar) e, quando acha,
    lat/lon/place e a origem ('gps' ou 'nome')."""
    slug = name_slug(filename)
    gps = video_gps(path)
    if gps:
        place = nearest_place(*gps)
        named = place_from_name(filename)
        cam = place_slug(place) if place else (place_slug(named["place"]) if named else f"ponto-{gps[0]:.4f}_{gps[1]:.4f}")
        return {"camera_id": f"celular:{cam or 'video'}", "lat": round(gps[0], 7), "lon": round(gps[1], 7),
                "place": place, "source": "gps"}
    named = place_from_name(filename)
    cam = f"celular:{place_slug(named['place']) if named else (slug or 'video')}"
    if named:
        lat, lon = road_point(named["lat"], named["lon"])
        return {"camera_id": cam, "lat": lat, "lon": lon, "place": named["place"], "source": "nome"}
    return {"camera_id": cam, "lat": None, "lon": None, "place": None, "source": None}


def add_pending(camera_id: str, username: Optional[str], recording: Optional[dict]) -> dict:
    """Vídeo enviado sem local conhecido: fica na lista "sem local" até alguém marcar no mapa.
    Se a câmera já tem ponto, só soma a gravação nele."""
    camera_id = check_camera_id(camera_id)
    with _lock:
        data = load_locations()
        prev = data.get(camera_id) or {}
    if prev.get("lat") is not None:
        return set_location(camera_id, prev["lat"], prev["lon"], prev.get("place"), None, username,
                            recording=recording, keep_note=True)
    with _lock:
        data = load_locations()
        if camera_id not in data and len(data) >= MAX_LOCATIONS:
            raise HTTPException(status_code=400, detail=f"Limite de {MAX_LOCATIONS} locais no mapa atingido.")
        prev = data.get(camera_id) or {}
        recs = list(prev.get("recordings") or [])
        if recording:
            recs = ([r for r in recs if r.get("file") != recording.get("file")] + [recording])[-MAX_RECORDINGS:]
        entry = {"lat": None, "lon": None, "place": None, "note": prev.get("note"), "source": "celular",
                 "pending": True, "updated_by": username,
                 "updated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z", "recordings": recs}
        data[camera_id] = entry
        _save_locations(data)
    return entry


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
def list_locations(request: Request):
    locs = load_locations()
    if (current_user(request) or {}).get("role") == "leitor":
        # leitor não vê quem marcou nem os nomes originais dos arquivos do celular
        locs = {k: {f: v for f, v in e.items() if f not in ("updated_by", "recordings")} for k, e in locs.items()
                if e.get("lat") is not None}     # pendentes têm id tirado do nome do arquivo
    return {"locations": locs}


class LocationRequest(BaseModel):
    camera_id: str = Field(..., min_length=1, max_length=100)
    lat: float
    lon: float
    place: Optional[str] = Field(default=None, max_length=120)
    note: Optional[str] = Field(default=None, max_length=300)


@router.put("/locations")
def put_location(req: LocationRequest, request: Request, db: Session = Depends(get_db)):
    camera_id = check_camera_id(req.camera_id)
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
def hotspots(request: Request, hours: Optional[int] = Query(default=None, ge=1, le=24 * 365),
             category: Optional[str] = Query(default=None, max_length=60),
             db: Session = Depends(get_db)):
    """Infrações por local marcado no mapa.

    Descarta o que a validação humana marcou como errado (is_correct = False). `rate_per_hour`
    usa as horas gravadas no local (duração dos vídeos), para comparar pontos com tempos diferentes.
    """
    locs = load_locations()
    if not locs:
        return {"hotspots": [], "categories": [], "pending": [], "totals": {"locations": 0, "violations": 0, "hours": 0}}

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

    out, pending = [], []
    leitor = (current_user(request) or {}).get("role") == "leitor"
    tot_v, tot_h = 0, 0.0
    for cam, loc in locs.items():
        p = per.get(cam, {"by_category": {}, "first": None, "last": None})
        if loc.get("lat") is None or loc.get("lon") is None:
            # enviado sem local: fora do mapa até alguém marcar
            # leitor não vê nomes de arquivo (o id vem do nome do vídeo)
            pending.append({"camera_id": f"vídeo sem local {len(pending) + 1}" if leitor else cam, "violations": sum(n for c, n in p["by_category"].items() if is_violation(c)),
                            "videos": len(loc.get("recordings") or [])})
            continue
        viol = {c: n for c, n in p["by_category"].items() if is_violation(c)}
        objects = {c: n for c, n in p["by_category"].items() if not is_violation(c)}
        v = viol.get(category, 0) if category else sum(viol.values())
        secs = _recorded_seconds(cam, loc)
        hrs = secs / 3600 if secs else None
        # Com filtro de período as horas gravadas não se restringem à janela: a taxa enganaria
        rate = round(v / hrs, 1) if hrs and not hours else None
        tot_v += v
        tot_h += hrs or 0
        out.append({
            "camera_id": cam, "lat": loc["lat"], "lon": loc["lon"], "place": loc.get("place"),
            "note": loc.get("note"), "violations": v, "violations_by_type": viol, "objects": objects,
            "recorded_hours": round(hrs, 2) if hrs else None,
            "rate_per_hour": rate,
            "first": p["first"].isoformat() + "Z" if p["first"] else None,
            "last": p["last"].isoformat() + "Z" if p["last"] else None,
        })
    out.sort(key=lambda h: h["violations"], reverse=True)
    return {"hotspots": out, "categories": sorted(all_cats), "pending": pending,
            "totals": {"locations": len(out), "violations": tot_v, "hours": round(tot_h, 2)},
            "rate_available": not hours}
