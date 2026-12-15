"""
demo.py — Acesso de teste (papel visitante): link /demo e teste de imagens (/api/demo).

- GET /demo: entra direto na conta compartilhada de demonstração e abre /teste.
- GET /api/demo/info: imagens de exemplo (sem capacete / sem cinto) e link do questionário.
- GET /api/demo/animal-sim: cena simulada de câmera de segurança (abandono de animal, tutor que
  fica com o animal, animal solto em veículo) passando pelo mesmo motor de regras dos vídeos.
- POST /api/demo/detect: roda os modelos numa imagem de exemplo ou enviada pela pessoa.
  Nada é gravado: nem a imagem, nem as detecções (não entram nos dados do TCC).

As imagens de exemplo vêm de datasets públicos CC BY 4.0 do Roboflow Universe
(créditos em static/demo/CREDITOS.md).
"""

from __future__ import annotations

import logging
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import anyio
import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response

from core.auth_middleware import current_user
from core.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

DEMO_DIR = Path(__file__).resolve().parent.parent / "static" / "demo"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000           # evita "bomba de descompressão" (PNG pequeno com dimensões enormes)

SAMPLES = [
    # Gravados no IFSULDEMINAS Campus Muzambinho (rostos e placas borrados): aparecem primeiro
    ("campus-auditorio-sem-capacete-1", "Auditório: piloto sem capacete", "capacete"),
    ("campus-auditorio-sem-capacete-2", "Auditório: os dois sem capacete", "capacete"),
    ("campus-auditorio-garupa-sem-capacete", "Auditório: garupa sem capacete (reta)", "capacete"),
    ("campus-eng-agronomica-sem-capacete-2", "Eng. Agronômica: piloto sem capacete", "capacete"),
    ("campus-eng-agronomica-garupa", "Eng. Agronômica: piloto sem capacete, garupa com", "capacete"),
    ("campus-eng-agronomica-de-costas", "Eng. Agronômica: capacete na mão", "capacete"),
    ("campus-auditorio-garupa-de-costas", "Auditório: garupa sem capacete (curva)", "capacete"),
    ("campus-predio-info-sem-cinto", "Prédio de Informática: sem cinto", "cinto"),
    ("campus-predio-info-celular", "Prédio de Informática: motorista ao celular", "celular"),
    ("moto-sem-capacete-1", "Moto sem capacete (3 pessoas)", "capacete"),
    ("moto-sem-capacete-2", "Moto sem capacete", "capacete"),
    ("moto-sem-capacete-3", "Moto sem capacete (garupa)", "capacete"),
    ("moto-sem-capacete-4", "Moto sem capacete (de longe)", "capacete"),
    ("carro-sem-cinto-1", "Motorista sem cinto", "cinto"),
    ("carro-sem-cinto-2", "Motorista sem cinto", "cinto"),
    ("carro-sem-cinto-3", "Motorista sem cinto", "cinto"),
    ("carro-sem-cinto-4", "Motorista sem cinto", "cinto"),
    ("moto-3-pessoas-1", "Moto com 3 pessoas", "outras"),
    ("moto-3-pessoas-2", "Scooter com 3 pessoas (avenida)", "outras"),
    ("moto-3-pessoas-3", "Scooter com 3 pessoas (curva)", "outras"),
]
_SAMPLE_IDS = {s[0] for s in SAMPLES}

# Resumo em português do que o modelo encontrou
SUMMARY = {
    "helmet_violation": "sem capacete",
    "seatbelt_violation": "sem cinto",
    "seatbelt_ok": "com cinto",
    "motorcycle": "moto",
    "vehicle": "veículo",
    "person": "pessoa",
    "moto_overload_violation": "moto com 3 ou mais pessoas",
    "animal": "animal",
    "animal_abandoned_violation": "animal abandonado ao sair do veículo",
    "animal_transport_violation": "animal solto em veículo em movimento",
    "phone_violation": "celular ao volante",
}

# A inferência usa CPU: no máximo 2 ao mesmo tempo, e 20 por minuto por pessoa
_slots = threading.BoundedSemaphore(2)
_RATE_WINDOW_S, _RATE_MAX = 60, 20
_recent: dict[str, deque] = {}
_rate_lock = threading.Lock()

_demo_logins: deque = deque()     # (instante, ip) dos acessos pelo link
DEMO_LOGINS_PER_IP = 10           # por 10 min: poucos endereços não derrubam as sessões dos outros


def _rate_ok(key: str) -> bool:
    now = time.time()
    with _rate_lock:
        q = _recent.setdefault(key, deque())
        while q and q[0] < now - _RATE_WINDOW_S:
            q.popleft()
        if len(q) >= _RATE_MAX:
            return False
        q.append(now)
        if len(_recent) > 5000:   # chaves antigas
            for k in [k for k, v in _recent.items() if not v]:
                _recent.pop(k, None)
        return True


@router.get("/demo", include_in_schema=False)
def demo_login(request: Request):
    """Link de demonstração: entra na conta visitante e abre a página de teste."""
    from api.auth import _ip, _set_cookie
    from infrastructure import auth_service as svc
    from infrastructure.database import database

    if not settings.AUTH_ENABLED:
        return RedirectResponse("/teste", status_code=303)
    if not settings.DEMO_ENABLED:
        return RedirectResponse("/login?demo=off", status_code=303)

    db = database.SessionLocal()
    try:
        token = request.cookies.get(settings.AUTH_COOKIE_NAME)
        if token and svc.resolve_session(db, token) is not None:
            return RedirectResponse("/teste", status_code=303)   # já logado (inclusive a equipe)

        ip = _ip(request)
        now = time.time()
        with _rate_lock:   # entradas pelo link a cada 10 min por endereço
            while _demo_logins and _demo_logins[0][0] < now - 600:
                _demo_logins.popleft()
            if sum(1 for _, i in _demo_logins if i == ip) >= DEMO_LOGINS_PER_IP:
                return JSONResponse(status_code=429, content={
                    "detail": "Muitos acessos a partir deste endereço. Aguarde alguns minutos."})
            _demo_logins.append((now, ip))

        user = svc.demo_user(db)
        if user is None:
            return RedirectResponse("/login?demo=off", status_code=303)
        token = svc.create_session(db, user, ip, request.headers.get("user-agent"),
                                   hours=settings.DEMO_SESSION_HOURS)
        svc.trim_sessions(db, user.id)   # sem linha de auditoria por acesso: a tabela cresceria sem limite
    finally:
        db.close()
    resp = RedirectResponse("/teste", status_code=303)
    _set_cookie(resp, request, token)
    resp.headers["cache-control"] = "no-store"
    return resp


@router.get("/api/demo/animal-sim")
def demo_animal_sim(cena: str = "abandono"):
    """Cena simulada de câmera de segurança passando pelas regras de animal (nada é gravado)."""
    from domain.animal_sim import SCENES, simulate
    if cena not in SCENES:
        raise HTTPException(status_code=404, detail="Cena desconhecida.")
    return Response(simulate(cena), media_type="application/json")


# Local do mapa -> prefixo das fotos de exemplo gravadas ali (as mesmas de "Testar com imagens")
CAMPUS_SAMPLES = {
    "celular:auditorio": "campus-auditorio-",
    "celular:predio-pedagogico-da-engenharia-agronomi": "campus-eng-agronomica-",
    "celular:predio-ped-informatica": "campus-predio-info-",
}
_campus_cache: dict = {"t": 0.0, "data": None}
_campus_lock = threading.Lock()


def _campus_summary(request: Request) -> dict:
    from api import campus
    db = campus.SessionLocal()
    try:
        hot = campus.hotspots(request, hours=None, category=None, db=db)
    finally:
        db.close()
    locs = campus.load_locations()
    out = []
    for h in hot["hotspots"]:
        if not h["camera_id"].startswith("celular:"):      # só a coleta encenada (celular na mão)
            continue
        prefix = CAMPUS_SAMPLES.get(h["camera_id"])
        out.append({
            "place": h.get("place") or "Ponto sem nome",
            "lat": h["lat"], "lon": h["lon"],
            "violations": int(h["violations"]),
            "by_type": {c: int(n) for c, n in (h.get("violations_by_type") or {}).items()},
            "seconds": round((h.get("recorded_hours") or 0) * 3600),
            "videos": len((locs.get(h["camera_id"]) or {}).get("recordings") or []),
            "samples": [i for i, _, _ in SAMPLES if prefix and i.startswith(prefix)],
        })
    return {"locations": out, "staged": True,
            "totals": {"locations": len(out), "violations": sum(x["violations"] for x in out),
                       "seconds": sum(x["seconds"] for x in out), "videos": sum(x["videos"] for x in out)}}


@router.get("/api/demo/campus")
def demo_campus(request: Request):
    """Mapa do campus para quem testa: só onde se gravou e quantas infrações a detecção achou.

    Nada que identifique os vídeos: sem nomes de arquivo, ids de câmera, observações nem vídeos
    ainda sem local (o visitante nunca vê as gravações). Cache de 60 s: é a mesma resposta para todos.
    """
    with _campus_lock:
        now = time.monotonic()
        if _campus_cache["data"] is not None and now - _campus_cache["t"] <= 60:
            return _campus_cache["data"]
        if now - _campus_cache.get("fail", -1e9) < 15:       # banco com problema: não refaz a consulta em fila
            if _campus_cache["data"] is not None:
                return _campus_cache["data"]
            raise HTTPException(status_code=503, detail="Mapa do campus indisponível agora. Tente daqui a pouco.")
        try:
            _campus_cache["data"], _campus_cache["t"] = _campus_summary(request), now
        except Exception as e:
            logger.warning(f"[DEMO] resumo do campus falhou: {e}")
            _campus_cache["fail"] = now
            if _campus_cache["data"] is not None:
                return _campus_cache["data"]           # dados antigos são melhores que nada
            raise HTTPException(status_code=503, detail="Mapa do campus indisponível agora. Tente daqui a pouco.")
        return _campus_cache["data"]


@router.get("/api/demo/info")
def demo_info(request: Request):
    u = current_user(request) or {}
    return {
        "samples": [{"id": i, "label": label, "kind": kind, "url": f"/static/demo/{i}.jpg",
                     "campus": i.startswith("campus-")} for i, label, kind in SAMPLES],
        "survey_url": settings.SURVEY_URL or None,
        "user": {"username": u.get("username"), "full_name": u.get("full_name"), "role": u.get("role"),
                 "shared": u.get("username") == settings.DEMO_USERNAME and u.get("role") == "visitante"},
        "live_max_minutes": settings.DEMO_LIVE_MAX_MINUTES,
    }


def image_size(content: bytes) -> Optional[tuple[int, int]]:
    """(largura, altura) lidas do cabeçalho de um JPEG ou PNG, sem decodificar a imagem."""
    if content[:8] == b"\x89PNG\r\n\x1a\n" and len(content) >= 24:
        w, h = struct.unpack(">II", content[16:24])
        return w, h
    if content[:2] == b"\xff\xd8":
        i = 2
        while i + 9 <= len(content):
            if content[i] != 0xFF:
                return None
            marker = content[i + 1]
            if marker == 0xFF:          # preenchimento
                i += 1
                continue
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            seg = struct.unpack(">H", content[i + 2:i + 4])[0]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack(">HH", content[i + 5:i + 9])
                return w, h
            i += 2 + seg
    return None


def _summary(detections: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    has_car = any(d.get("category") == "vehicle" for d in detections)
    for d in detections:
        if d.get("category") == "seatbelt_ok" and not has_car:
            continue   # o modelo de cinto às vezes acerta "com cinto" em quem está de moto
        # O modelo de capacete marca "com capacete" com a categoria "motorcycle" (mesma do banco e do
        # painel); no resumo isso contava cada piloto com capacete como mais uma moto.
        name = ("com capacete" if d.get("label") == "BikesHelmets"
                else SUMMARY.get(d.get("category") or "") or d.get("display"))   # display: modelo extra
        if name:
            out[name] = out.get(name, 0) + 1
    return out


def _detect(content: bytes) -> Optional[dict]:
    """Decodifica e detecta (em thread, já com a vaga do semáforo). None = imagem ilegível."""
    from api.upload import process_image_frame
    frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    # visitante: só os 2 maiores carros (o modelo do celular é o mais pesado; vaga do semáforo)
    return process_image_frame(frame, "teste_visitante", save_frames=False, full_pipeline=True, persist=False,
                               phone_max_cars=2,
                               still_rules=True)


@router.post("/api/demo/detect")
async def demo_detect(request: Request, file: Optional[UploadFile] = File(default=None),
                      sample: Optional[str] = Form(default=None)):
    """Detecta motos, veículos, pessoas, capacete, cinto e celular ao volante numa imagem. Não grava nada."""
    u = current_user(request) or {}
    from api.auth import _ip
    if not _rate_ok(f"{u.get('username')}|{_ip(request)}"):
        return JSONResponse(status_code=429, content={"detail": "Muitos testes seguidos. Aguarde um minuto."})

    if sample:
        if sample not in _SAMPLE_IDS:
            return JSONResponse(status_code=400, content={"detail": "Imagem de exemplo desconhecida."})
        content = (DEMO_DIR / f"{sample}.jpg").read_bytes()
    elif file is not None:
        content = await file.read(MAX_IMAGE_BYTES + 1)
        if len(content) > MAX_IMAGE_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Imagem muito grande (máximo de 10 MB)."})
    else:
        return JSONResponse(status_code=400, content={"detail": "Escolha uma imagem de exemplo ou envie uma foto."})

    size = image_size(content)   # confere as dimensões antes de decodificar (bomba de descompressão)
    if size is None or not (0 < size[0] * size[1] <= MAX_PIXELS):
        return JSONResponse(status_code=400, content={
            "detail": "Não foi possível ler a imagem. Envie uma foto JPG ou PNG de até 25 megapixels."})

    if not await anyio.to_thread.run_sync(lambda: _slots.acquire(timeout=20)):
        return JSONResponse(status_code=429, content={"detail": "Muitos testes ao mesmo tempo. Tente de novo."})
    try:
        result = await anyio.to_thread.run_sync(_detect, content)
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content={"detail": "Detector indisponível no momento."})
    except Exception:
        logger.exception("[DEMO] Erro no teste de imagem")
        return JSONResponse(status_code=500, content={"detail": "Erro ao processar a imagem."})
    finally:
        _slots.release()
    if result is None:
        return JSONResponse(status_code=400, content={"detail": "Não foi possível ler a imagem."})
    return {"preview": result.get("preview"), "resolution": result.get("resolution"),
            "summary": _summary(result.get("detections", [])),
            # nomes do resumo que são infração de modelo extra (a página marca em vermelho)
            "violations": sorted({d["display"] for d in result.get("detections", [])
                                  if d.get("display") and str(d.get("category", "")).endswith("_violation")}),
            "detections": [{"category": d.get("category"), "label": d.get("label"),
                            "confidence": d.get("confidence"),
                            **({"display": d["display"]} if d.get("display") else {})}
                           for d in result.get("detections", [])],
            "models": result.get("models", {})}
