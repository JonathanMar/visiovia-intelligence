"""
Endpoints de processamento de câmera ao vivo para o dashboard.

Fluxo:
  POST /api/live/start          → inicia processamento de uma URL de câmera (RTSP ou HTTP-HLS/MJPEG público)
  POST /api/live/stop           → para o processamento
  GET  /api/live/status         → retorna estado atual e métricas
  GET  /api/live/stream         → SSE com frames anotados em base64 + lista de detecções JSON
"""

from __future__ import annotations

import asyncio
import base64
import copy
import logging
import time
import queue
import threading
import unicodedata
import uuid as _uuid
from collections import deque
from dataclasses import asdict
from typing import AsyncGenerator, Optional

import anyio
import cv2
import numpy as np
from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import JSONResponse, StreamingResponse

from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel
from infrastructure.storage.frame_storage import save_frame, generate_frame_id, save_original
from core.settings import settings
from infrastructure.detectors.helmet_live import LiveHelmetChecker, LiveSeatbeltChecker
from infrastructure.detectors.phone_live import LivePhoneChecker
from domain.line_crossing import (
    CameraMotionGuard, LineCrossingDetector, VirtualLine, image_direction_labels,
)
from domain.zone_rules import (
    RULE_LINE_KIND_LABELS, RULE_LINE_KINDS, ZONE_CATEGORIES, ZONE_KIND_LABELS, ZONE_KINDS,
    RuleLine, Zone, ZoneRuleEngine, ZoneRuleParams,
)

logger = logging.getLogger(__name__)
_REAL_THREAD = threading.Thread   # a classe real (os testes trocam threading.Thread por falsos)

router = APIRouter(prefix="/api/live")

# ── Câmeras públicas de tráfego pré-configuradas ────────────────────────────
# Fontes HTTP com baixa latência e sem autenticação.
# Nota: streams RTSP de câmeras públicas reais precisam de ffmpeg instalado.
# Aqui usamos fontes abertas que funcionam via OpenCV VideoCapture diretamente.
PUBLIC_CAMERAS = {
    # "line": linha de contagem padrão da câmera [x1, y1, x2, y2] normalizados.
    # "rules": zonas e linhas de regra padrão (mesmo formato de validacao/zonas.json); valem
    # quando zonas.json não tem nada salvo para a câmera. Conferidas nos quadros da transmissão
    # em 2026-12-08; se o canal mexer no enquadramento, ajuste pelo painel (Zonas).
    "br101_itajai": {
        "label": "Itajaí (SC) - BR-101 (Real)",
        "url": "youtube:NwbOe1Mb__M",
        "description": "Câmera ao vivo da rodovia BR-101 (Viaduto Reinaldo Schmithausen)",
        "line": [0.5, 0.42, 0.5, 0.95],      # vertical: o fluxo da pista da frente é horizontal
    },
    "tubarao_cruzamento": {
        "label": "Tubarão (SC) - cruzamento (Real)",
        "url": "youtube:aL0NXRp-dcY",
        "speed": False,                       # sem km/h aqui: vista/ângulo ruins para a estimativa
        "description": "Cruzamento das ruas Expedicionário e Padre Nóbrega: dois semáforos, duas faixas de pedestres, "
                       "placa de proibido seguir em frente e muitas motos",
        "line": [0.5, 0.45, 0.5, 0.95],
        "rules": {
            "zones": [
                {"name": "faixa esquerda", "kind": "crosswalk",
                 "points": [[0.06, 0.55], [0.27, 0.465], [0.355, 0.50], [0.09, 0.61]]},
                {"name": "faixa direita", "kind": "crosswalk",
                 "points": [[0.585, 0.49], [0.70, 0.455], [0.875, 0.535], [0.82, 0.59]]},
            ],
            "lines": [
                # placa "proibido seguir em frente" na esquina da direita: entrar na rua da
                # direita a partir do cruzamento (subindo na imagem) é proibido
                {"name": "proibido seguir em frente", "kind": "forbidden",
                 "points": [[0.71, 0.445], [0.92, 0.515]], "direction": "subindo"},
                # semáforos (conferidos em 43 quadros de 2026-12-10, à noite): o de x≈0,54 controla a
                # rua da esquerda e o de x≈0,38, a rua da direita (fases opostas).
                # Linha na borda de saída de cada faixa de pedestres: só conta quem atravessou a faixa
                {"name": "semáforo rua da esquerda", "kind": "red_light",
                 "points": [[0.09, 0.61], [0.355, 0.50]], "direction": "descendo",
                 "light": [0.536, 0.294, 0.55, 0.344]},
                {"name": "semáforo rua da direita", "kind": "red_light",
                 "points": [[0.585, 0.49], [0.82, 0.59]], "direction": "descendo",
                 "light": [0.378, 0.292, 0.393, 0.347]},
            ],
            "params": {},
        },
    },
    "itaocara_rotatoria": {
        "label": "Itaocara (RJ) - rotatória com PARE (Real)",
        "url": "youtube:Xun9vhN7LVU",
        "speed": False,                       # sem km/h aqui: vista/ângulo ruins para a estimativa
        "description": "Rotatória; PARE pintado na pista da direita, antes da rua de cima. Motos passam perto da câmera",
        "line": [0.5, 0.62, 0.5, 1.0],
        "rules": {
            "zones": [],
            "lines": [
                # "PARE" pintado na pista da direita, para quem SOBE em direção à rua de cima
                # (o texto fica de pé para quem sobe; trajetórias de 4 min conferidas em 2026-12-08)
                {"name": "PARE", "kind": "stop", "points": [[0.90, 0.585], [0.995, 0.595]],
                 "direction": "subindo"},
            ],
            "params": {},
        },
    },
    "natal_prudente": {
        "label": "Natal (RN) - faixa de pedestres (Real)",
        "url": "youtube:b2TVbZ4jZBc",
        "speed": False,                       # sem km/h aqui: vista/ângulo ruins para a estimativa
        "description": "Av. Prudente de Morais: cruzamento com semáforo e faixa de pedestres larga em primeiro plano",
        "line": [0.2, 0.55, 0.95, 0.55],
        "rules": {
            "zones": [
                {"name": "faixa", "kind": "crosswalk",
                 "points": [[0.33, 0.68], [0.65, 0.56], [0.86, 0.64], [0.56, 0.97]]},
            ],
            "lines": [],
            "params": {},
        },
    },
    "santafe_rotatoria": {
        "label": "Santa Fé do Sul (SP) - rotatória (Real)",
        "url": "youtube:DG5krIK5cR0",
        "speed": False,                       # sem km/h aqui: vista/ângulo ruins para a estimativa
        "description": "Rotatória principal, perto do Campus II da UNIFUNEC",
    },
    "tamoios_sp": {
        "label": "Caraguatatuba (SP) - Rod. dos Tamoios (Real)",
        "url": "youtube:KxHrK0fnXdo",
        "description": "Trevo do Indaiá, chegada da Rodovia dos Tamoios",
    },
    "demo_synthetic": {
        "label": "Câmera Sintética (Demo TCC)",
        "url": "synthetic",
        "description": "Gera frames de tráfego sintético",
    },
}

_TEAM_CFG_KEYS = ("line_coords", "zones", "rule_lines", "zone_params")

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def _video_cameras() -> dict[str, dict]:
    """Vídeos gravados em settings.VIDEOS_DIR, expostos como câmeras 'video:<arquivo>'."""
    import os
    folder = settings.VIDEOS_DIR
    if not os.path.isdir(folder):
        return {}
    cams = {}
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in VIDEO_EXTS:
            cams[f"video:{name}"] = {
                "label": f"Vídeo gravado: {name}",
                "url": f"file:{path}",
                "description": "Vídeo gravado processado frame a frame (tempo do vídeo)",
            }
    return cams


def _role(request: Optional[Request]) -> Optional[str]:
    from core.auth_middleware import current_user
    u = current_user(request) if request is not None else None
    return u["role"] if u else None


def _visitor(request: Optional[Request]) -> bool:
    """Visitante só vê as câmeras públicas: nunca os vídeos gravados (nem o nome deles)."""
    return _role(request) == "visitante"


def _session_key(request: Optional[Request]) -> Optional[str]:
    """Identifica a sessão (o link /demo é uma conta só, compartilhada por todos os visitantes)."""
    if request is None:
        return None
    from core.security import token_hash
    token = request.cookies.get(settings.AUTH_COOKIE_NAME)
    return token_hash(token) if token else None


def _visitor_label(label: str) -> str:
    return label.replace(" (Real)", "")


def _visitor_can_see_current() -> bool:
    return _live_state.get("camera_id") in PUBLIC_CAMERAS


def _available_cameras() -> dict[str, dict]:
    """Câmeras públicas + vídeos gravados (lista recalculada a cada chamada)."""
    return {**PUBLIC_CAMERAS, **_video_cameras()}


from pydantic import BaseModel, Field

class LineConfigRequest(BaseModel):
    x1: float = 0.0
    y1: float = 0.5
    x2: float = 1.0
    y2: float = 0.5


# Sentidos possíveis na imagem (ver domain.line_crossing.image_direction_labels)
DIRECTION_CHOICES = ("descendo", "subindo", "para a direita", "para a esquerda")


class ZoneIn(BaseModel):
    name: str = Field(max_length=80)
    kind: str                       # no_parking | sidewalk | crosswalk
    points: list[list[float]]       # [[x, y], ...] normalizados [0-1]


class RuleLineIn(BaseModel):
    name: str = Field(max_length=80)
    kind: str                       # forbidden | stop | solid | red_light
    points: list[list[float]]       # [[x1, y1], [x2, y2]] normalizados
    direction: Optional[str] = None # sentido na imagem em que a regra vale; None = qualquer
    light: Optional[list[float]] = None   # red_light: caixa do semáforo [x1, y1, x2, y2] normalizada


class ZonesConfigRequest(BaseModel):
    # limites: cada linha de semáforo recorta e converte a imagem em todo quadro
    zones: list[ZoneIn] = Field(default_factory=list, max_length=50)
    lines: Optional[list[RuleLineIn]] = Field(default=None, max_length=30)   # None = mantém as linhas atuais
    params: Optional[dict] = None   # campos de ZoneRuleParams (ex.: {"parking_dwell_s": 120})
    camera_id: Optional[str] = None # padrão: câmera da sessão atual


class DirectionConfigRequest(BaseModel):
    allowed: Optional[str] = None   # None = sem regra de sentido (não gera infração)


# ── Estado global da sessão ao vivo ──────────────────────────────────────────
_live_state: dict = {
    "running": False,
    "camera_id": None,
    "camera_label": None,
    "url": None,
    "thread": None,
    "started_at": None,
    "frames_processed": 0,
    "total_detections_live": 0,
    "vehicle_count_live": 0,
    "resolution": "640x480",
"line_coords": [0.0, 0.5, 1.0, 0.5],  # [x1, y1, x2, y2] normalizados [0-1]
        "max_speed": 60.0,                    # limite de velocidade em km/h
        "fps": 0.0,
    "last_frame_b64": None,        # JPEG base64 do último frame anotado
    "last_detections": [],          # lista de dicts das últimas detecções
    "error": None,
    "finished": False,             # vídeo gravado chegou ao fim
    "video_total_frames": 0,
    # Linha virtual com sentido de circulação (domain/line_crossing.py)
    "line_events": [],             # eventos {linha, track_id, classe, sentido, frame, tempo_s}
    "line_direction_counts": {},   # {"descendo": n, "subindo": m, ...}
    "camera_stable": True,
    "camera_unstable_ratio": 0.0,  # fração de frames com câmera em movimento (eventos pausados)
    "allowed_direction": None,     # sentido permitido; cruzar no oposto = contramão (infração)
    "wrong_way_count": 0,
    # Capacete (helmet.onnx em recortes das motos rastreadas)
    "helmet_enabled": False,
    "helmet_counts": {},           # {"com_capacete": n, "sem_capacete": m} (motos decididas)
    # Cinto (seatbelt.onnx em recortes dos carros/caminhões/ônibus rastreados)
    "seatbelt_enabled": False,
    "seatbelt_counts": {},         # {"com_cinto": n, "sem_cinto": m} (veículos decididos)
    # Celular ao volante (experimental, LIVE_PHONE)
    "phone_enabled": False,
    "phone_counts": {},            # {"com_celular": n}
    # Regras de zona (domain/zone_rules.py): polígonos normalizados por câmera
    "zones": [],                   # [{"name", "kind", "points": [[x, y], ...]}]
    "rule_lines": [],              # linhas de regra (PARE, movimento proibido); não mexem na linha de contagem
    "zone_params": {},             # sobrescreve ZoneRuleParams (ex.: parking_dwell_s)
    "frames_skipped": 0,           # quadros pulados para acompanhar o tempo real (VIDEO_DROP_FRAMES)
    "zone_counts": {},             # {categoria: n}
    "zone_events": [],             # eventos {categoria, track_id, classe, zona, frame, tempo_s, ...}
    # Painel de infrações ao lado da câmera: últimas ocorrências (com recorte) e contagem por tipo
    "infractions": [],             # [{id, categoria, rotulo, veiculo, detalhe, hora, foto}]
    "infraction_counts": {},       # {categoria: n}
    "infractions_seq": 0,
    "monitored": [],               # categorias que esta câmera consegue detectar agora
}
INFRACTIONS_MAX = 30

# Nomes das infrações e dos veículos para o painel (mesmos termos do painel da equipe)
INFRACTION_LABELS = {
    "speed_violation": "Excesso de velocidade",
    "helmet_violation": "Sem capacete",
    "seatbelt_violation": "Sem cinto",
    "phone_violation": "Celular ao volante",
    "wrong_way_violation": "Contramão",
    "forbidden_crossing_violation": "Movimento proibido",
    "stop_sign_violation": "Não parou no PARE",
    "illegal_parking_violation": "Estacionamento proibido",
    "sidewalk_violation": "Na calçada",
    "pedestrian_priority_violation": "Não deu preferência ao pedestre",
    "crosswalk_stop_violation": "Parado na faixa",
    "moto_overload_violation": "Moto com 3 ou mais pessoas",
    "animal_abandoned_violation": "Abandono de animal",
    "animal_transport_violation": "Animal solto no veículo",
    "bike_lane_violation": "Veículo na ciclofaixa",
    "bus_lane_violation": "Veículo na faixa de ônibus",
    "bus_stop_violation": "Parado no ponto de ônibus",
    "intersection_block_violation": "Parado no cruzamento",
    "solid_line_violation": "Cruzou linha contínua",
    "red_light_violation": "Avançou o sinal vermelho",
}
VEHICLE_LABELS = {"car": "carro", "motorcycle": "moto", "bus": "ônibus", "truck": "caminhão",
                  "bicycle": "bicicleta", "person": "pessoa"}
_ZONE_KIND_CATEGORIES = {"no_parking": ["illegal_parking_violation"], "sidewalk": ["sidewalk_violation"],
                         "crosswalk": ["pedestrian_priority_violation", "crosswalk_stop_violation"],
                         "bike_lane": ["bike_lane_violation"], "bus_lane": ["bus_lane_violation"],
                         "bus_stop": ["bus_stop_violation"], "intersection": ["intersection_block_violation"]}
_LINE_KIND_CATEGORIES = {"forbidden": ["forbidden_crossing_violation"], "stop": ["stop_sign_violation"],
                         "solid": ["solid_line_violation"], "red_light": ["red_light_violation"]}


def _monitored(speed: bool, helmet: bool, seatbelt: bool, phone: bool, allowed_dir: Optional[str],
               zones: list, lines: list) -> list[str]:
    """Infrações que a câmera consegue apontar com a configuração atual (ordem do painel)."""
    cats = []
    if speed:
        cats.append("speed_violation")
    if helmet:
        cats.append("helmet_violation")
    cats.append("moto_overload_violation")       # regra de zona: vale sempre
    if seatbelt:
        cats.append("seatbelt_violation")
    if phone:
        cats.append("phone_violation")
    if allowed_dir:
        cats.append("wrong_way_violation")
    for ln in lines:
        cats += _LINE_KIND_CATEGORIES.get(ln.get("kind"), [])
    for z in zones:
        cats += _ZONE_KIND_CATEGORIES.get(z.get("kind"), [])
    return list(dict.fromkeys(cats))


def _thumb(img: np.ndarray, bbox) -> Optional[str]:
    """Recorte do veículo (com margem) em JPEG base64 pequeno, para o painel de infrações."""
    try:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if max(x1, y1, x2, y2) <= 1.0:            # caixas do laço são normalizadas (0–1)
            x1, x2, y1, y2 = x1 * w, x2 * w, y1 * h, y2 * h
        mx, my = (x2 - x1) * 0.25, (y2 - y1) * 0.25
        x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = img[y1:y2, x1:x2]
        k = 160 / max(crop.shape[:2])
        if k < 1:
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))),
                              interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        return base64.b64encode(buf).decode("ascii") if ok else None
    except Exception:
        return None


def _infraction_item(d: dict, img: np.ndarray, seq: int) -> dict:
    cat = d.get("category", "")
    veh = d.get("vehicle_class") or d.get("classe") or d.get("label") or ""
    detalhe = ""
    if cat == "speed_violation" and d.get("speed_kmh"):
        detalhe = f"{round(float(d['speed_kmh']))} km/h"
    return {"id": seq, "categoria": cat, "rotulo": INFRACTION_LABELS.get(cat, cat),
            "veiculo": VEHICLE_LABELS.get(str(veh).lower(), ""), "detalhe": detalhe,
            "ts": time.time(), "foto": _thumb(img, d["bbox"]) if d.get("bbox") else None}
ZONE_EVENTS_MAX = 500

# Classes que geram eventos de circulação na linha
LINE_EVENT_CLASSES = ("car", "motorcycle", "bus", "truck", "bicycle")
LINE_EVENTS_MAX = 500

_state_lock = threading.Lock()

# Sessões de câmeras públicas abertas por visitantes: uma por câmera, várias ao mesmo tempo
# (limite DEMO_LIVE_MAX_SESSIONS, por causa da CPU). Quem escolhe uma câmera já aberta assiste junto;
# a sessão fecha sozinha quando ninguém a assiste há VIEWER_TIMEOUT_S. A sessão da equipe
# (_live_state, vídeos do TCC) fica separada e não é afetada.
_BASE_STATE: dict = copy.deepcopy(_live_state)
_public_sessions: dict[str, dict] = {}     # camera_id -> estado da sessão
_visitor_cam: dict[str, str] = {}          # sessão do visitante -> camera_id que ele assiste
VIEWER_TIMEOUT_S = 90


def _visitor_state(request: Optional[Request]) -> Optional[dict]:
    """Sessão pública que este visitante está assistindo (chamar com _state_lock)."""
    cam = _visitor_cam.get(_session_key(request) or "")
    return _public_sessions.get(cam) if cam else None


def _touch(st: dict, request: Optional[Request]) -> None:
    key = _session_key(request)
    if key:
        st.setdefault("viewers", {})[key] = time.time()


def _leave(key: Optional[str]) -> bool:
    """O visitante deixa a câmera que assistia; sem mais ninguém, ela fecha (chamar com _state_lock)."""
    cam = _visitor_cam.pop(key or "", None)
    st = _public_sessions.get(cam) if cam else None
    if st is None:
        return False
    st.get("viewers", {}).pop(key, None)
    now = time.time()
    if not any(now - t < VIEWER_TIMEOUT_S for t in st.get("viewers", {}).values()):
        st["running"] = False
    return True


def _get_detector():
    """Tenta carregar o COCODetector real; usa o adaptador de demo se os modelos não existem."""
    try:
        import sys, os
        service_dir = os.path.dirname(os.path.abspath(__file__))
        if service_dir not in sys.path:
            sys.path.insert(0, service_dir)
        from infrastructure.detectors.coco_detector import COCODetector
        return COCODetector()
    except Exception as e:
        logger.warning("[LIVE] Detector real indisponível (%s). Usando adaptador demo.", e)
        return None


def _ccw(A: tuple[int, int], B: tuple[int, int], C: tuple[int, int]) -> bool:
    """Verifica se três pontos estão ordenados no sentido anti-horário (Counter-Clockwise)."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def _line_segments_intersect(P1: tuple[int, int], P2: tuple[int, int], Q1: tuple[int, int], Q2: tuple[int, int]) -> bool:
    """
    Verifica se o segmento de reta P1->P2 (Linha de Contagem) cruza com Q1->Q2 (Trajetória do Veículo).
    Funciona para QUALQUER ângulo ou orientação da linha (horizontal, vertical, diagonal ou inclinada).
    """
    return (_ccw(P1, Q1, Q2) != _ccw(P2, Q1, Q2)) and (_ccw(P1, P2, Q1) != _ccw(P1, P2, Q2))


class SpeedConfigRequest(BaseModel):
    max_speed: float = Field(60.0, ge=1.0, le=300.0)    # limite em km/h
    dist_meters: Optional[float] = None   # obsoleto: a escala vem do tamanho do veículo (ignorado)


# Velocidade estimada: a escala (metros por pixel) vem do PRÓPRIO veículo, pelo comprimento típico da
# classe, medido na direção em que ele anda. A escala fixa antiga ("X m na altura do quadro") ignorava
# a perspectiva: na BR-101 (Itajaí) e na Tamoios ela dava até 180 km/h para carros a 20-40 km/h.
# Caminhão fica no menor valor razoável: o COCO chama picape e van de "truck" e é melhor subestimar
# do que acusar excesso falso.
VEHICLE_LENGTH_M = {"car": 4.5, "motorcycle": 2.0, "bicycle": 1.8, "bus": 12.0, "truck": 7.0}
SPEED_WINDOW_S = 1.0        # deslocamento medido no último segundo (não quadro a quadro: tremor da caixa)
SPEED_MIN_SPAN_S = 0.5      # ... com pelo menos isso de trilha e 3 pontos
SPEED_MIN_MOVE_PX = 4.0     # menos que isso na janela = parado (tremor)
SPEED_EDGE = 0.01           # caixa encostada na borda está cortada: não entra na conta
SPEED_MAX_SIZE_RATIO = 1.8  # caixa que muda mais que isso de tamanho na janela: medida descartada
SPEED_MAX_VERTICAL = 2.0    # movimento vertical maior que isso × horizontal: vista de frente, não estima
SPEED_STOPPED_FRAC = 0.1    # andou menos que isso × o próprio tamanho na janela: parado
SPEED_HOLD_S = 1.0          # sem medida nova (borda, troca de id): mantém a última por no máx. isso


class StreamClock:
    """Relógio da velocidade a partir do carimbo do quadro (CAP_PROP_POS_MSEC).

    O laço processa os quadros em sequência, mais devagar que 1/fps: o relógio real andava 3-4x mais
    que o vídeo entre dois quadros. Carimbo ausente: relógio real. Carimbo repetido: não anda.
    Descontinuidade (volta, ou salto de 2 s ou mais: recarga do HLS, reconexão): anda 1/fps."""

    def __init__(self, fps: float = 30.0):
        self.t = 0.0
        self.fps = fps if fps and fps > 0 else 30.0
        self._pos: Optional[float] = None
        self._wall: Optional[float] = None
        self._pos_since: Optional[float] = None      # relógio real desde a última mudança do carimbo
        self.stuck = False

    def tick(self, pos_s: float, wall_s: float) -> float:
        if pos_s and pos_s > 0 and self._pos is not None and pos_s == self._pos and self._pos_since is not None \
                and wall_s - self._pos_since > 1.0:
            if not self.stuck:
                logger.warning("[LIVE] Carimbo do stream parado; velocidade passa a usar o relógio real.")
            self.stuck = True                        # backend devolve carimbo constante: relógio real
        if pos_s and pos_s > 0 and not self.stuck:
            if self._pos is not None:
                step = pos_s - self._pos
                self.t += step if 0.0 <= step < 2.0 else 1.0 / self.fps
                if step != 0:
                    self._pos_since = wall_s
            else:
                self._pos_since = wall_s
            self._pos = pos_s
        else:
            if self._wall is not None:
                self.t += max(0.0, wall_s - self._wall)
            if not self.stuck:
                self._pos = None
        self._wall = wall_s
        return self.t


def _window_speed_kmh(hist) -> Optional[float]:
    """Velocidade da trilha pelo histórico [(t, cx, cy, w, h, borda, rótulo)] em pixels; None = sem dados.

    Mediana dos passos da janela (um salto isolado, troca de id, não vira velocidade), em
    comprimentos do próprio veículo; classe e tamanho só da janela."""
    if not hist:
        return None
    t_end = hist[-1][0]
    win = [p for p in hist if p[0] >= t_end - SPEED_WINDOW_S and not p[5]]
    if len(win) < 3 or win[-1][0] - win[0][0] < SPEED_MIN_SPAN_S:
        return None
    a, b = win[0], win[-1]
    dx, dy = b[1] - a[1], b[2] - a[2]
    dist = float(np.hypot(dx, dy))
    if dist < SPEED_MIN_MOVE_PX:
        return 0.0
    if abs(dy) > SPEED_MAX_VERTICAL * abs(dx):
        # vindo de frente/indo embora: a caixa no sentido do movimento inclui a altura do veículo
        # (não encurta com a perspectiva) e a medida sairia ~4x baixa; não estima
        return None
    labels: dict = {}
    for p in win:
        labels[p[6]] = labels.get(p[6], 0) + 1
    length = VEHICLE_LENGTH_M.get(max(labels, key=labels.get))
    if length is None:
        return None
    # extensão da caixa na direção do movimento ≈ comprimento do veículo na imagem
    exts = [abs(dx) / dist * p[3] + abs(dy) / dist * p[4] for p in win]
    if min(exts) <= 1.0 or max(exts) / min(exts) > SPEED_MAX_SIZE_RATIO:
        return None                       # tamanho mudou demais: troca de id ou caixa cortada
    ext = float(np.median(exts))
    if dist < SPEED_STOPPED_FRAC * ext:
        return 0.0                        # andou menos que 1/10 do próprio tamanho em 1 s: parado
    # passo projetado na direção do movimento: o tremor da caixa (para os lados) se cancela
    ux, uy = dx / dist, dy / dist
    steps = [((q[1] - p[1]) * ux + (q[2] - p[2]) * uy) / (q[0] - p[0])
             for p, q in zip(win, win[1:]) if q[0] > p[0]]
    if not steps:
        return None
    return max(0.0, float(np.median(steps))) * (length / ext) * 3.6


class CentroidTracker:
    """
    Rastreador de Centróides com Radar Virtual (Medição de Velocidade) e Linha Angulada.
    Estima velocidade em km/h e identifica infrações de excesso de velocidade.
    """

    def __init__(self, max_disappeared: int = 15, max_distance: int = 90):
        self.next_object_id = 1
        self.objects: dict[int, tuple[int, int]] = {}           # id -> (cx, cy)
        self.timestamps: dict[int, float] = {}                   # id -> timestamp (s)
        self.speeds: dict[int, float] = {}                       # id -> velocidade estimada (km/h)
        self.categories: dict[int, str] = {}                     # id -> category
        self.disappeared: dict[int, int] = {}                    # id -> frames desaparecido
        self.counted_ids: set[int] = set()                       # ids já contados ao cruzar a linha
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.unique_vehicle_count = 0
        self.last_cross_event_time = 0
        self.frame_count: dict[int, int] = {}                    # id -> frames tracked
        self.history: dict[int, deque] = {}                      # id -> [(t, cx, cy, w, h, borda, rótulo)] px
        self.speed_at: dict[int, float] = {}                     # id -> instante da última medida válida

    def _remember(self, obj_id: int, det: dict, frame_w: int, frame_h: int, now: float) -> None:
        x1, y1, x2, y2 = det.get("bbox", [0, 0, 1, 1])
        edge = x1 < SPEED_EDGE or y1 < SPEED_EDGE or x2 > 1 - SPEED_EDGE or y2 > 1 - SPEED_EDGE
        h = self.history.setdefault(obj_id, deque(maxlen=120))
        h.append((now, (x1 + x2) / 2 * frame_w, (y1 + y2) / 2 * frame_h, (x2 - x1) * frame_w,
                  (y2 - y1) * frame_h, edge, det.get("label")))
        while h and h[0][0] < now - 2 * SPEED_WINDOW_S:
            h.popleft()

    def _forget(self, obj_id: int) -> None:
        for d in (self.objects, self.timestamps, self.speeds, self.categories, self.disappeared,
                  self.frame_count, self.history, self.speed_at):
            d.pop(obj_id, None)

    def update(self, detections: list[dict], frame_w: int, frame_h: int, line_coords: list[float], max_speed: float = 60.0, now: Optional[float] = None) -> list[dict]:
        """
        Atualiza rastreamento, calcula velocidade em km/h e verifica cruzamento da linha.

        now: instante do frame em segundos. Para vídeo gravado, passe o tempo do
        vídeo (não o relógio) para que a velocidade independa do ritmo de processamento.
        """
        if now is None:
            now = time.time()
        lx1, ly1, lx2, ly2 = line_coords
        P1 = (int(lx1 * frame_w), int(ly1 * frame_h))
        P2 = (int(lx2 * frame_w), int(ly2 * frame_h))

        input_centroids = []
        input_dets = []
        for det in detections:
            bbox = det.get("bbox", [0, 0, 1, 1])
            x1, y1 = int(bbox[0] * frame_w), int(bbox[1] * frame_h)
            x2, y2 = int(bbox[2] * frame_w), int(bbox[3] * frame_h)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            input_centroids.append((cx, cy))
            input_dets.append(det)

        # Se não houver detecções no frame atual
        if len(input_centroids) == 0:
            for obj_id in list(self.objects.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._forget(obj_id)
            return input_dets

        # Se não há objetos rastreados no momento
        if len(self.objects) == 0:
            for i, (cx, cy) in enumerate(input_centroids):
                obj_id = self.next_object_id
                self.objects[obj_id] = (cx, cy)
                self.timestamps[obj_id] = now
                self.speeds[obj_id] = 0.0
                self.categories[obj_id] = input_dets[i].get("category", "other")
                self.disappeared[obj_id] = 0
                self.frame_count[obj_id] = 0
                self.next_object_id += 1
                input_dets[i]["track_id"] = obj_id
                input_dets[i]["speed_kmh"] = 0.0
                self._remember(obj_id, input_dets[i], frame_w, frame_h, now)
            return input_dets

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # Matriz de Distâncias Euclidianas
        # Só associa objetos do mesmo grupo (veículo, pessoa, animal): um cachorro dentro do
        # carro ou na guia não pode herdar o id do carro/da pessoa (velocidade e contagem falsas).
        def _grp(cat):
            return "a" if cat == "animal" else "p" if cat == "person" else "v"
        obj_grp = [_grp(self.categories.get(oid)) for oid in object_ids]
        det_grp = [_grp(d.get("category")) for d in input_dets]
        D = np.zeros((len(object_centroids), len(input_centroids)), dtype=np.float32)
        for i, (ox, oy) in enumerate(object_centroids):
            for j, (cx, cy) in enumerate(input_centroids):
                D[i, j] = np.hypot(ox - cx, oy - cy) + (1e6 if obj_grp[i] != det_grp[j] else 0.0)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            if D[row, col] > self.max_distance:
                continue

            obj_id = object_ids[row]
            prev_pt = self.objects[obj_id]
            curr_pt = input_centroids[col]

            # ── Estimação de Velocidade (Radar Virtual) ──
            # Deslocamento no último segundo, em comprimentos do próprio veículo (ver VEHICLE_LENGTH_M)
            self.frame_count[obj_id] = self.frame_count.get(obj_id, 0) + 1
            self._remember(obj_id, input_dets[col], frame_w, frame_h, now)
            calc = _window_speed_kmh(self.history[obj_id])
            prev_speed = self.speeds.get(obj_id, 0.0)
            if calc is None:
                # borda, troca de id, vista de frente: mantém a última por pouco tempo, depois zera
                fresh = now - self.speed_at.get(obj_id, -1e9) <= SPEED_HOLD_S
                speed_kmh = prev_speed if fresh else 0.0
                input_dets[col]["speed_estimated"] = fresh   # False: painel mostra "N/D", não 0
            else:
                speed_kmh = round(calc if prev_speed <= 0 else 0.5 * calc + 0.5 * prev_speed, 1)
                self.speed_at[obj_id] = now
            speed_kmh = min(speed_kmh, 180.0)
            self.speeds[obj_id] = speed_kmh
            self.objects[obj_id] = curr_pt
            self.timestamps[obj_id] = now
            self.categories[obj_id] = input_dets[col].get("category", "other")
            self.disappeared[obj_id] = 0

            input_dets[col]["track_id"] = obj_id
            input_dets[col]["speed_kmh"] = speed_kmh

            # Checa Infração de Velocidade
            cat = input_dets[col].get("category")
            if cat in ("vehicle", "motorcycle") and calc is not None and speed_kmh > max_speed:
                input_dets[col]["is_speed_violation"] = True
                input_dets[col]["category"] = "speed_violation"
                orig_label = input_dets[col].get("label", "vehicle")
                # label continua sendo a classe (estatísticas); o texto de excesso é só visual
                input_dets[col]["display_label"] = f"{orig_label} [EXCESSO {speed_kmh:.0f}km/h]"

            # ── Verificação de Cruzamento da Linha Angulada ──
            if cat in ("vehicle", "motorcycle", "speed_violation") and obj_id not in self.counted_ids:
                if _line_segments_intersect(P1, P2, prev_pt, curr_pt):
                    self.counted_ids.add(obj_id)
                    self.unique_vehicle_count += 1
                    self.last_cross_event_time = time.time()  # relógio: usado só para o efeito visual
                    input_dets[col]["just_crossed"] = True
                    logger.info(f"[RADAR] 🚗 Veículo #{obj_id} a {speed_kmh}km/h cruzou o gatilho! Total único: {self.unique_vehicle_count}")

            used_rows.add(row)
            used_cols.add(col)

        # Trata objetos que sumiram
        unused_rows = set(range(0, len(object_centroids))) - used_rows
        for row in unused_rows:
            obj_id = object_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self._forget(obj_id)

        # Registra novos objetos
        unused_cols = set(range(0, len(input_centroids))) - used_cols
        for col in unused_cols:
            (cx, cy) = input_centroids[col]
            obj_id = self.next_object_id
            self.objects[obj_id] = (cx, cy)
            self.timestamps[obj_id] = now
            self.speeds[obj_id] = 0.0
            self.categories[obj_id] = input_dets[col].get("category", "other")
            self.disappeared[obj_id] = 0
            self.frame_count[obj_id] = 0
            self.next_object_id += 1
            input_dets[col]["track_id"] = obj_id
            input_dets[col]["speed_kmh"] = 0.0
            self._remember(obj_id, input_dets[col], frame_w, frame_h, now)

        return input_dets


def _draw_detections(frame: np.ndarray, detections: list[dict], tracker: Optional[CentroidTracker] = None, line_coords: Optional[list[float]] = None) -> np.ndarray:
    """Desenha bounding boxes, IDs rastreados e a Linha de Contagem Virtuais Personalizada."""
    h, w = frame.shape[:2]

    coords = line_coords or [0.0, 0.5, 1.0, 0.5]
    P1 = (int(coords[0] * w), int(coords[1] * h))
    P2 = (int(coords[2] * w), int(coords[3] * h))

    # Desenha Linha Virtual de Contagem
    just_crossed = tracker and (time.time() - tracker.last_cross_event_time < 0.8)
    line_color = (0, 255, 0) if just_crossed else (255, 212, 0)  # Verde se cruzou, senão Ciano
    line_thickness = 3 if just_crossed else 2

    cv2.line(frame, P1, P2, line_color, line_thickness)
    cv2.circle(frame, P1, 5, line_color, -1)
    cv2.circle(frame, P2, 5, line_color, -1)

    # Texto alinhado ao meio da linha
    mid_x = (P1[0] + P2[0]) // 2
    mid_y = (P1[1] + P2[1]) // 2
    line_text = f"GATILHO  |  CONTAGEM: {tracker.unique_vehicle_count if tracker else 0}"
    cv2.putText(frame, line_text, (max(10, mid_x - 80), max(20, mid_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, line_color, 1, cv2.LINE_AA)

    # Categorias de infração → destaque vermelho
    VIOLATION_CATEGORIES = {"speed_violation", "helmet_violation", "no_helmet", "wrong_way_violation",
                            "seatbelt_violation", "phone_violation", *ZONE_CATEGORIES}

    COLOR_MAP = {
        "vehicle":          (255, 140,   0),   # laranja
        "person":           (  0, 200,  80),   # verde
        "motorcycle":       (  0, 165, 255),   # azul-claro
        "helmet":           ( 50, 100, 255),   # azul
        "helmet_violation": (  0,   0, 230),   # vermelho-escuro
        "no_helmet":        (  0,   0, 230),
        "speed_violation":  (  0,   0, 255),   # vermelho puro
        "animal":           (180, 105, 255),   # rosa
        "other":            (160, 160, 160),
    }

    # Cor pulsante para infrações (alterna entre vermelho vivo e amarelo)
    pulse = int(time.time() * 4) % 2 == 0
    VIOLATION_COLOR     = (0,  30, 255) if pulse else (0, 200, 255)   # BGR: vermelho / amarelo
    VIOLATION_BG_COLOR  = (0,  20, 180) if pulse else (0, 140, 200)

    for det in detections:
        label    = det.get("display_label") or det.get("label", "?")
        category = det.get("category", "other")
        conf     = det.get("confidence", 0.0)
        bbox     = det.get("bbox", [0, 0, 1, 1])
        track_id = det.get("track_id")
        is_viol  = (
            category in VIOLATION_CATEGORIES
            or det.get("is_speed_violation")
            or det.get("helmet_violation")
        )

        x1 = int(bbox[0] * w)
        y1 = int(bbox[1] * h)
        x2 = int(bbox[2] * w)
        y2 = int(bbox[3] * h)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        if is_viol:
            # ── Destaque de infração: borda dupla vermelha pulsante ──────────
            box_color = VIOLATION_COLOR
            # Sombra externa (caixa maior)
            cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), VIOLATION_BG_COLOR, 2)
            # Borda principal grossa
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
            # Badge ⚠ no canto superior direito da caixa
            warn_x = max(x1, x2 - 22)
            warn_y = max(0,  y1 -  2)
            cv2.rectangle(frame, (warn_x, warn_y), (warn_x + 22, warn_y + 18), box_color, -1)
            cv2.putText(frame, "!", (warn_x + 7, warn_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            # Centróide vermelho maior
            cv2.circle(frame, (cx, cy), 6, box_color, -1)
        else:
            box_color = COLOR_MAP.get(category, (160, 160, 160))
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        id_str    = f" #{track_id}" if track_id is not None else ""
        speed_val = det.get("speed_kmh", 0)
        speed_str = f" {speed_val:.0f}km/h" if speed_val > 1 else ""
        text = f"{label}{id_str}{speed_str} {conf*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        lbl_y1 = max(0, y1 - th - 6)
        cv2.rectangle(frame, (x1, lbl_y1), (x1 + tw + 6, y1), box_color, -1)
        cv2.putText(frame, text, (x1 + 3, max(10, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    # Overlay de status no topo
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 32), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    n_det  = len(detections)
    n_viol = sum(1 for d in detections if d.get("category") in VIOLATION_CATEGORIES or d.get("is_speed_violation"))
    ts      = time.strftime("%H:%M:%S")
    v_count = tracker.unique_vehicle_count if tracker else 0
    status_txt = f"VisioVia Live  |  {v_count} unicos  |  {n_det} na tela"
    if n_viol:
        status_txt += f"  |  {n_viol} INFRACOES"
    cv2.putText(frame, status_txt, (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 212, 255), 1, cv2.LINE_AA)
    return frame


def _make_synthetic_frame(frame_idx: int) -> np.ndarray:
    """Gera um frame sintético de tráfego animado."""
    W, H = 640, 480
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:] = (55, 60, 65)

    # Pista e calçada
    cv2.rectangle(img, (0, 0), (70, H), (110, 110, 115), -1)
    cv2.line(img, (W // 2, 0), (W // 2, H), (0, 200, 240), 3)
    cv2.line(img, (15, 0), (15, H), (240, 240, 240), 2)
    cv2.line(img, (W - 15, 0), (W - 15, H), (240, 240, 240), 2)

    # Carro (vermelho-escuro)
    cy = (80 + frame_idx * 6) % (H - 100)
    cv2.rectangle(img, (W // 2 + 30, cy), (W // 2 + 140, cy + 110), (30, 30, 180), -1)
    cv2.rectangle(img, (W // 2 + 42, cy + 18), (W // 2 + 128, cy + 80), (170, 170, 200), -1)

    # Moto (laranja)
    my = (H - 130 - frame_idx * 5) % (H - 100)
    cv2.rectangle(img, (W // 2 - 105, my), (W // 2 - 58, my + 80), (0, 130, 245), -1)
    cv2.circle(img, (W // 2 - 81, my + 12), 11, (230, 50, 50), -1)  # capacete

    # Pedestre (verde)
    py = (70 + frame_idx * 4) % (H - 55)
    cv2.circle(img, (35, py), 9, (210, 210, 215), -1)
    cv2.rectangle(img, (27, py + 9), (43, py + 40), (0, 185, 75), -1)

    return img


def _synthetic_detect(frame: np.ndarray) -> list[dict]:
    """Heurística de detecção por cor para frames sintéticos."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    dets = []

    # Vermelho → carro
    for (lo, hi, lbl, cat) in [
        ([0, 60, 80],  [12, 255, 255], "car",        "vehicle"),
        ([10, 80, 100],[25, 255, 255], "motorcycle",  "motorcycle"),
        ([40, 60, 60], [85, 255, 255], "person",      "person"),
    ]:
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 400:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            dets.append({
                "label": lbl, "category": cat, "confidence": 0.92,
                "bbox": [x/w, y/h, (x+bw)/w, (y+bh)/h], "is_motorcycle": lbl == "motorcycle",
            })
    return dets


def _ensure_tls_ca_bundle() -> None:
    """Garante que o OpenSSL embutido do OpenCV encontre os certificados CA para streams HTTPS."""
    import os
    if os.environ.get("SSL_CERT_FILE"):
        return
    for candidate in (
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
    ):
        if os.path.isfile(candidate):
            os.environ["SSL_CERT_FILE"] = candidate
            return
    try:
        import certifi
        ca_path = certifi.where()
        if os.path.isfile(ca_path):
            os.environ["SSL_CERT_FILE"] = ca_path
    except Exception:
        pass


def _direction_counts(crossing: LineCrossingDetector) -> dict:
    counts: dict = {}
    for ev in crossing.events:
        counts[ev.direction] = counts.get(ev.direction, 0) + 1
    return counts


def _wrong_way(direction: str, allowed: Optional[str], crossing: Optional[LineCrossingDetector]) -> bool:
    """Contramão: há sentido permitido, ele vale para esta linha e o cruzamento foi no oposto."""
    if not allowed or crossing is None:
        return False
    labels = crossing.lines[0].direction_labels
    return allowed in labels and direction in labels and direction != allowed


def _draw_line_events_overlay(img: np.ndarray, crossing: Optional[LineCrossingDetector], cam_stable: bool,
                              detections: Optional[list] = None, wrong_way_ids: Optional[set] = None,
                              allowed: Optional[str] = None, wrong_way_count: int = 0) -> None:
    """Rodapé do frame (contagem por sentido / câmera em movimento) e destaque da contramão."""
    if crossing is None:
        return
    h, w = img.shape[:2]
    for d in detections or ():
        if wrong_way_ids and d.get("track_id") in wrong_way_ids and d.get("bbox"):
            x1, y1, x2, y2 = d["bbox"]
            p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
            cv2.rectangle(img, p1, p2, (0, 0, 255), 3)
            lx = max(0, p2[0] - 150)        # selo no canto direito (o rótulo da classe fica à esquerda)
            cv2.rectangle(img, (lx, max(0, p1[1] - 22)), (p2[0], p1[1]), (0, 0, 255), -1)
            cv2.putText(img, f"CONTRAMAO #{d.get('track_id')}", (lx + 4, max(14, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    labels = crossing.lines[0].direction_labels
    rule = allowed if allowed in labels else None
    if cam_stable:
        counts = _direction_counts(crossing)
        text = "SENTIDO  " + "  |  ".join(f"{lbl}: {counts.get(lbl, 0)}" for lbl in labels)
        if rule:
            text += f"  |  permitido: {rule}  |  CONTRAMAO: {wrong_way_count}"
        color = (80, 80, 255) if (rule and wrong_way_count) else (255, 255, 255)
    else:
        text = "CAMERA EM MOVIMENTO - eventos de sentido pausados"
        color = (80, 180, 255)
    cv2.rectangle(img, (0, h - 28), (w, h), (30, 30, 30), -1)
    cv2.putText(img, text, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


# ── Zonas: persistência por câmera e desenho ─────────────────────────────────
ZONE_COLORS = {"no_parking": (0, 140, 255), "sidewalk": (200, 120, 255), "crosswalk": (255, 255, 255),
               "bike_lane": (200, 170, 0), "bus_lane": (220, 90, 30), "bus_stop": (60, 160, 230),
               "intersection": (180, 60, 220)}
LINE_COLORS = {"forbidden": (0, 0, 255), "stop": (0, 0, 200), "solid": (255, 0, 255), "red_light": (0, 0, 255)}
LIGHT_STATE_COLORS = {"red": (0, 0, 255), "yellow": (0, 215, 255), "green": (0, 200, 0)}
LIGHT_STATE_TEXT = {"red": "VERMELHO", "yellow": "AMARELO", "green": "VERDE"}
LINE_TAGS = {"forbidden": "PROIBIDO", "stop": "PARE", "solid": "CONTINUA", "red_light": "SEMAFORO"}


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
ZONE_SHORT = {"forbidden_crossing_violation": "MOVIMENTO PROIBIDO", "stop_sign_violation": "NAO PAROU NO PARE",
              "illegal_parking_violation": "ESTAC. PROIBIDO", "sidewalk_violation": "NA CALCADA",
              "pedestrian_priority_violation": "PREF. PEDESTRE", "crosswalk_stop_violation": "PARADO NA FAIXA",
              "moto_overload_violation": "MOTO +1 PASSAG.", "animal_abandoned_violation": "ANIMAL ABANDONADO",
              "animal_transport_violation": "ANIMAL SOLTO NO VEICULO",
              "bike_lane_violation": "NA CICLOFAIXA",
              "bus_lane_violation": "NA FAIXA DE ONIBUS",
              "bus_stop_violation": "PARADO NO PONTO",
              "intersection_block_violation": "PARADO NO CRUZAMENTO",
              "solid_line_violation": "CRUZOU LINHA CONT.", "red_light_violation": "AVANCOU O VERMELHO"}


def _load_zones_file() -> dict:
    import json
    from pathlib import Path
    p = Path(settings.ZONES_PATH)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as e:
        logger.warning("[LIVE] zonas.json ilegível (%s); ignorado", e)
        return {}


def _save_zones_file(camera_id: str, zones: list[dict], params: dict, lines: Optional[list] = None) -> None:
    import json
    import os
    from pathlib import Path
    p = Path(settings.ZONES_PATH)
    data = _load_zones_file()
    data[camera_id] = {"zones": zones, "params": params, "lines": lines or []}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _build_zone_engine(zones: list[dict], params: dict, previous: Optional[ZoneRuleEngine] = None,
                       lines: Optional[list[dict]] = None) -> ZoneRuleEngine:
    valid, valid_lines = [], []
    for z in zones:
        try:
            valid.append(Zone.from_dict(z))
        except (ValueError, TypeError, OverflowError) as e:
            logger.warning("[LIVE] zona ignorada: %s", e)
    for ln in lines or []:
        try:
            rl = RuleLine.from_dict(ln)
        except (ValueError, TypeError, OverflowError) as e:
            logger.warning("[LIVE] linha de regra ignorada: %s", e)
            continue
        if any(o.name == rl.name for o in valid_lines):   # zonas.json à mão: o semáforo é indexado pelo nome
            logger.warning("[LIVE] linha de regra com nome repetido ignorada: %s", rl.name)
            continue
        valid_lines.append(rl)
    known = ZoneRuleParams.__dataclass_fields__
    prm = ZoneRuleParams()
    for k, v in (params or {}).items():          # zonas.json editado à mão: ignora só o valor ruim
        if k not in known:
            continue
        try:
            prm = ZoneRuleParams(**{**asdict(prm), k: v})
        except (ValueError, TypeError) as e:
            logger.warning("[LIVE] parâmetro de zona ignorado: %s", e)
    eng = ZoneRuleEngine(valid, prm, lines=valid_lines)
    if previous is not None:            # zonas mudaram no meio da sessão: mantém o histórico
        eng.events = previous.events
        eng._fired = previous._fired
        eng._bus_votes = previous._bus_votes        # sem isso, o ônibus já na faixa volta a ser "truck"
        eng._track_seen = previous._track_seen
    return eng


def _draw_zones(img: np.ndarray, engine: Optional[ZoneRuleEngine], detections: list, cam_stable: bool) -> None:
    if engine is None:
        return
    h, w = img.shape[:2]
    if engine.zones:
        overlay = img.copy()
        for z in engine.zones:
            pts = np.array([[int(x * w), int(y * h)] for x, y in z.points], dtype=np.int32)
            color = ZONE_COLORS.get(z.kind, (200, 200, 200))
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
            name = _ascii(z.name)               # fonte Hershey do OpenCV só desenha ASCII ("??" nos acentos)
            (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            tx, ty = int(pts[0][0]), max(th + 4, int(pts[0][1]))
            cv2.rectangle(img, (tx - 2, ty - th - 3), (tx + tw + 2, ty + 3), (0, 0, 0), -1)
            cv2.putText(img, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        alpha = 0.18 if cam_stable else 0.06
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    for ln in engine.lines:
        (x1, y1), (x2, y2) = ln.points
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        color = LINE_COLORS.get(ln.kind, (0, 0, 255))
        if ln.kind == "red_light":                 # a linha mostra a cor lida, não "vermelho" fixo
            color = LIGHT_STATE_COLORS.get(engine.light_states().get(ln.name, "unknown"), (160, 160, 160))
        cv2.line(img, p1, p2, (0, 0, 0), 6, cv2.LINE_AA)        # contorno: a linha contínua fica sobre a pintura
        cv2.line(img, p1, p2, color, 3, cv2.LINE_AA)
        tag = LINE_TAGS.get(ln.kind, "PROIBIDO")
        if ln.kind == "red_light":                 # estado em texto também (não só por cor)
            tag = LIGHT_STATE_TEXT.get(engine.light_states().get(ln.name, "unknown"), "SEM LEITURA")
        name = _ascii(ln.name)
        text = tag if name.upper() == tag else f"{name}: {tag}"   # sem "PARE: PARE"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tx = max(2, min(min(p1[0], p2[0]) + 4, w - tw - 6))                # não corta na borda
        ty = max(th + 4, min(p1[1], p2[1]) - 8)
        cv2.rectangle(img, (tx - 3, ty - th - 4), (tx + tw + 3, ty + 4), (0, 0, 0), -1)
        cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if ln.light is not None:                   # caixa do semáforo na cor que está sendo lida
            st = engine.light_states().get(ln.name, "unknown")
            lc = LIGHT_STATE_COLORS.get(st, (160, 160, 160))
            bx1, by1, bx2, by2 = ln.light
            q1, q2 = (int(bx1 * w) - 2, int(by1 * h) - 2), (int(bx2 * w) + 2, int(by2 * h) + 2)
            cv2.rectangle(img, q1, q2, (0, 0, 0), 5)
            cv2.rectangle(img, q1, q2, lc, 3)
            # rótulo com o nome da linha: liga cada semáforo à sua linha
            (bw, bh), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            bxl, byl = max(2, min(q1[0], w - bw - 4)), max(bh + 3, q1[1] - 5)
            cv2.rectangle(img, (bxl - 2, byl - bh - 3), (bxl + bw + 2, byl + 3), (0, 0, 0), -1)
            cv2.putText(img, name, (bxl, byl), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    flagged = engine.flagged()
    for d in detections:
        cat = flagged.get(d.get("track_id"))
        if cat is None or not d.get("bbox"):
            continue
        x1, y1, x2, y2 = d["bbox"]
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        cv2.rectangle(img, p1, p2, (0, 0, 255), 3)
        txt = f"{ZONE_SHORT.get(cat, cat)} #{d.get('track_id')}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (p1[0], p2[1]), (p1[0] + tw + 8, p2[1] + th + 8), (0, 0, 255), -1)
        cv2.putText(img, txt, (p1[0] + 4, p2[1] + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)


def _make_helmet_checker() -> Optional[LiveHelmetChecker]:
    """Verificador de capacete do Live (None se desativado ou sem helmet.onnx)."""
    if not settings.LIVE_HELMET:
        return None
    checker = LiveHelmetChecker()
    return checker if checker.enabled else None


def _make_seatbelt_checker() -> Optional[LiveSeatbeltChecker]:
    """Verificador de cinto do Live (None se desativado ou sem seatbelt.onnx)."""
    if not settings.LIVE_SEATBELT:
        return None
    checker = LiveSeatbeltChecker()
    return checker if checker.enabled else None


def _make_phone_checker() -> Optional[LivePhoneChecker]:
    """Celular ao volante (experimental; None se desligado em LIVE_PHONE ou sem modelo)."""
    if not settings.LIVE_PHONE:
        return None
    checker = LivePhoneChecker()
    return checker if checker.enabled else None


def _persist_records(annotated: np.ndarray, frame: np.ndarray, to_save: list[dict], camera_id: str) -> None:
    """Salva o snapshot (anotado + original) e os registros de um quadro no banco."""
    try:
        fid = generate_frame_id()
        saved_path = save_frame(annotated, fid)
        save_original(frame, saved_path)   # imagem limpa p/ conjuntos de teste

        db = SessionLocal()
        try:
            for d in to_save:
                db.add(
                    DetectionModel(
                        id=str(_uuid.uuid4()),
                        label=d.get("label", "unknown"),
                        category=d.get("category"),
                        confidence=d.get("confidence", 0.0),
                        bbox=d.get("bbox", []),
                        camera_id=camera_id,
                        # "radar-crossing" marca o registro da travessia da linha:
                        # /api/stats conta veículos por ele (= contador do Live)
                        source_model=d.get("source_model") or ("radar-crossing" if d.get("just_crossed") else "radar-virtual"),
                        frame_path=saved_path,
                        track_id=str(d.get("track_id", "")),
                        speed_kmh=d.get("speed_kmh", 0.0),
                    )
                )
            db.commit()
            logger.debug(f"[LIVE] Salvou {len(to_save)} detecção(ões) no DB (frame {fid})")
        finally:
            db.close()
    except Exception as ex_db:
        import traceback
        logger.error(f"[LIVE] Erro ao salvar no DB: {ex_db}\n{traceback.format_exc()}")


def _persist_worker(q: "queue.Queue") -> None:
    while True:
        item = q.get()
        try:
            if item is None:
                return
            _persist_records(*item)
        finally:
            q.task_done()


def _stream_view(img: np.ndarray) -> np.ndarray:
    """Reduz o quadro anotado para a largura de transmissão (sem ampliar)."""
    h, w = img.shape[:2]
    max_w = settings.LIVE_STREAM_MAX_WIDTH
    if max_w > 0 and w > max_w:   # 0 (ou negativo) desliga a redução
        return cv2.resize(img, (max_w, max(1, round(h * max_w / w))), interpolation=cv2.INTER_AREA)
    return img


def _live_processing_loop(url: str, camera_id: str, state: Optional[dict] = None):
    """Loop de captura e inferência em thread separada com Rastreamento & Linha Virtuais.

    ``state``: dicionário da sessão. Padrão: a sessão da equipe (``st``); câmeras públicas
    abertas por visitantes têm sessão própria (``_public_sessions``), para várias rodarem juntas.
    """
    st = _live_state if state is None else state
    with _state_lock:
        my_session = st.get("session", 0)

    def mine() -> bool:
        """Esta thread ainda é a da sessão atual? (chamar com _state_lock)

        Uma thread antiga que demora a parar não pode escrever quadros na sessão seguinte:
        o visitante que abre uma câmera pública logo depois veria o vídeo gravado da equipe.
        """
        return st.get("session", 0) == my_session

    detector = _get_detector()
    tracker = CentroidTracker(max_disappeared=15, max_distance=90)
    is_synthetic = (url == "synthetic")
    is_file = url.startswith("file:")
    no_speed = PUBLIC_CAMERAS.get(camera_id, {}).get("speed") is False   # sem km/h nesta câmera pública
    video_fps = 0.0
    # Eventos de circulação com sentido. Com câmera em movimento (celular na mão) os
    # eventos ficam pausados: a linha estática não acompanha a cena.
    motion_guard = CameraMotionGuard()
    crossing: Optional[LineCrossingDetector] = None
    crossing_key = None
    wrong_way_ids: set = set()       # track_ids que cruzaram na contramão (destacados no vídeo)
    helmet = _make_helmet_checker()
    seatbelt = _make_seatbelt_checker()
    phone = _make_phone_checker()
    zone_engine: Optional[ZoneRuleEngine] = None
    zone_key = None
    with _state_lock:
        st["helmet_enabled"] = helmet is not None
        st["seatbelt_enabled"] = seatbelt is not None
        st["phone_enabled"] = phone is not None
    wall_start = time.time()

    cap = None
    if not is_synthetic:
        actual_url = url[len("file:"):] if is_file else url
        if url.startswith("youtube:"):
            import shutil
            import subprocess
            import sys

            video_id = url.split("youtube:")[1]
            watch_url = f"https://www.youtube.com/watch?v={video_id}"
            try:
                logger.info("[LIVE] Resolvendo URL do YouTube (ID %s) via yt-dlp...", video_id)
                yt_dlp_base = None
                try:
                    import yt_dlp  # noqa: F401
                    yt_dlp_base = [sys.executable, "-m", "yt_dlp"]
                except Exception:
                    yt_dlp_bin = shutil.which("yt-dlp")
                    if yt_dlp_bin:
                        yt_dlp_base = [yt_dlp_bin]

                if not yt_dlp_base:
                    raise RuntimeError(
                        "yt-dlp não está instalado. Instale com: pip install yt-dlp"
                    )

                # Live YouTube streams são HLS (m3u8); evite filtros "best" (pre-merged) e protocol^=http.
                fmt_candidates = [
                    "bestvideo[height<=720][protocol*=m3u8]/bestvideo[height<=720]/best[height<=720]/best",
                    "bestvideo[protocol*=m3u8]/bestvideo/best",
                ]
                attempts = []
                for fmt in fmt_candidates:
                    attempts.append(yt_dlp_base + ["-g", "-f", fmt, watch_url])
                    attempts.append(yt_dlp_base + ["--js-runtimes", "node", "-g", "-f", fmt, watch_url])
                # fallback sem seletor de formato (yt-dlp escolhe; pode retornar video+audio)
                attempts.append(yt_dlp_base + ["-g", watch_url])
                for browser in ("firefox", "chrome", "chromium"):
                    attempts.append(
                        yt_dlp_base
                        + ["--cookies-from-browser", browser, "-g", watch_url]
                    )

                last_err = None
                actual_url = None
                for cmd in attempts:
                    try:
                        output = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE, timeout=45)
                        # yt-dlp -g pode retornar múltiplas URLs (video+audio). OpenCV precisa de 1 URL.
                        urls = [line.strip() for line in output.splitlines() if line.strip().startswith("http")]
                        if not urls:
                            continue
                        # Prefere manifest HLS (live) ou URL única.
                        candidate = next((u for u in urls if ".m3u8" in u), urls[0])
                        if len(urls) > 1 and ".m3u8" not in candidate:
                            # video+audio separados não funcionam bem com cv2.VideoCapture; tenta próximo comando
                            last_err = RuntimeError(f"yt-dlp retornou {len(urls)} URLs separadas (video+audio)")
                            continue
                        actual_url = candidate
                        break
                    except Exception as cmd_err:
                        last_err = cmd_err
                        continue

                if not actual_url:
                    raise ValueError(f"Nenhuma URL extraída do yt-dlp: {last_err}")

            except Exception as e:
                logger.error("[LIVE] Erro ao extrair link do YouTube: %s", e)
                with _state_lock:
                    if mine():
                        st["error"] = f"Falha ao carregar YouTube ID {video_id}: {e}"
                        st["running"] = False
                return

        if isinstance(actual_url, str) and actual_url.startswith("https://"):
            _ensure_tls_ca_bundle()

        cap = cv2.VideoCapture(actual_url)
        if not cap.isOpened():
            with _state_lock:
                if mine():
                    st["error"] = f"Não foi possível abrir câmera: {url}"
                    st["running"] = False
            return
        if is_file:
            video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            with _state_lock:
                st["video_total_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            logger.info("[LIVE] Vídeo gravado: %s (%.2f fps, %d frames)",
                        actual_url, video_fps, st["video_total_frames"])

    frame_idx = 0
    fps_counter = 0
    fps_start = time.time()
    JPEG_QUALITY = settings.LIVE_STREAM_JPEG_QUALITY
    _last_saved_time: dict = {}   # track_id → timestamp da última vez que foi salvo no DB
    prev_frame_gray = None        # para detectar frames duplicados (YouTube HLS)
    dup_streak = 0
    MAX_DUP_SKIP = 10
    speed_time = 0.0
    speed_clock = StreamClock(cap.get(cv2.CAP_PROP_FPS) if cap is not None else 30.0)   # tempo do stream
    frames_skipped = 0
    speed_ids: set = set()        # veículos já listados no painel por excesso de velocidade
    with _state_lock:
        drop_frames = bool(st.get("drop_frames", settings.VIDEO_DROP_FRAMES))
        persist = bool(st.get("persist", True))   # sessão aberta por visitante não grava
    persist_q: queue.Queue = queue.Queue(maxsize=32)
    persist_thread = threading.Thread(target=_persist_worker, args=(persist_q,), daemon=True,
                                      name=f"live-persist-{camera_id}")
    persist_thread.start()

    logger.info("[LIVE] Loop iniciado com Linha de Contagem: camera=%s url=%s", camera_id, url[:40])

    try:
        while True:
            with _state_lock:
                if not st["running"] or not mine():
                    break
                persist = bool(st.get("persist", True))   # a equipe pode assumir a câmera
                if st.get("public_session") and time.time() - max(
                        st.get("viewers", {}).values(), default=st.get("started_at") or time.time()) > VIEWER_TIMEOUT_S:
                    logger.info("[LIVE] Câmera pública %s fechada: ninguém assistindo.", camera_id)
                    st["running"] = False
                    break
                if (not persist and st.get("started_at")
                        and time.time() - st["started_at"] > settings.DEMO_LIVE_MAX_MINUTES * 60):
                    logger.info("[LIVE] Câmera aberta por visitante encerrada pelo limite de tempo.")
                    st["running"] = False
                    st["error"] = "Tempo do teste encerrado. Abra a câmera de novo para continuar."
                    break

            try:
                if is_synthetic:
                    frame = _make_synthetic_frame(frame_idx)
                    time.sleep(0.033)  # ~30 FPS sintético
                else:
                    # Vídeo gravado em tempo real: se o processamento ficou para trás do relógio,
                    # pula quadros (grab sem decodificar a imagem) em vez de exibir em câmera lenta.
                    if is_file and video_fps and settings.VIDEO_REALTIME and drop_frames:
                        behind = int((time.time() - wall_start) * video_fps) - frame_idx - 1
                        for _ in range(max(0, min(behind, int(video_fps)))):
                            if not cap.grab():
                                break
                            frame_idx += 1
                            frames_skipped += 1
                    ret, frame = cap.read()
                    if not ret:
                        if is_file:
                            logger.info("[LIVE] Fim do vídeo gravado (%d frames).", frame_idx)
                            persist_q.join()   # registros gravados antes de anunciar o fim
                            with _state_lock:
                                if mine():
                                    st["finished"] = True
                                    st["running"] = False
                            break
                        time.sleep(0.1)
                        continue
                    # Redimensiona mantendo proporção apenas se a imagem for maior que 1280px
                    h_orig, w_orig = frame.shape[:2]
                    if w_orig > 1280:
                        new_h = int(h_orig * (1280 / w_orig))
                        frame = cv2.resize(frame, (1280, new_h))

                    # ── Detecta frames duplicados (comum em YouTube HLS) ─────────────
                    # Não se aplica a vídeo gravado: lá todo frame é real.
                    # Só descarta cópias praticamente idênticas, e nunca mais que
                    # MAX_DUP_SKIP seguidas. O limite antigo (diferença média < 2,0 contra o
                    # último quadro aceito) congelava cenas calmas: um carro ocupa pouco do
                    # quadro e quase não muda a média, e a comparação ficava presa ao 1º quadro.
                    gray = None if is_file else cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
                    if gray is not None and prev_frame_gray is not None and dup_streak < MAX_DUP_SKIP:
                        if float(np.mean(cv2.absdiff(gray, prev_frame_gray))) < 0.3:
                            dup_streak += 1
                            continue
                    dup_streak = 0
                    if gray is not None:
                        prev_frame_gray = gray

                frame_idx += 1
                # Relógio do frame: tempo do vídeo para arquivo gravado, relógio real nos demais.
                frame_time = (frame_idx / video_fps) if is_file else time.time()
                # Relógio da VELOCIDADE: tempo do próprio stream. O laço lê os quadros em sequência e
                # demora mais que 1/fps para processar cada um; o relógio real andava 3-4x mais que o
                # vídeo entre dois quadros. Sem carimbo confiável, usa o relógio real.
                if is_file or cap is None:
                    speed_time = frame_time
                else:
                    speed_time = speed_clock.tick((cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0, time.time())
                if is_file and settings.VIDEO_REALTIME:
                    ahead = frame_time - (time.time() - wall_start)
                    if ahead > 0:
                        time.sleep(ahead)
                fps_counter += 1

                # Inferência
                detector_ready = detector is not None and getattr(detector, "session", None) is not None
                if detector_ready:
                    try:
                        detections = detector.detect(frame)
                    except Exception:
                        logger.exception("[LIVE] Falha na inferência; usando fallback")
                        detections = _synthetic_detect(frame) if is_synthetic else []
                else:
                    if is_synthetic:
                        detections = _synthetic_detect(frame)
                    else:
                        detections = []
                        with _state_lock:
                            if mine():
                                if not st.get("error"):
                                    st["error"] = (
                                        "Modelo COCO não encontrado (models_local/yolov8n.onnx). "
                                        "Detecção desativada para câmera real; use Demo Sintética ou instale os modelos."
                                    )
                                st["running"] = False
                        break

                with _state_lock:
                    current_line_coords = list(st.get("line_coords", [0.0, 0.5, 1.0, 0.5]))
                    max_spd = float(st.get("max_speed", 60.0))
                    allowed_dir = st.get("allowed_direction")
                    zones_cfg = list(st.get("zones", []))
                    lines_cfg = list(st.get("rule_lines", []))
                    zone_params_cfg = dict(st.get("zone_params", {}))

                # Rastreamento de Centróide, Radar Virtual de Velocidade e Cruzamento da Linha Angulada
                detections = tracker.update(
                    detections, frame.shape[1], frame.shape[0], current_line_coords,
                    max_speed=max_spd, now=speed_time
                )
                if is_file or no_speed:
                    # Vídeo gravado (celular): o movimento da câmera contamina a velocidade,
                    # então não exibimos km/h nem marcamos excesso. Contagem e detecção seguem.
                    # Câmeras públicas marcadas "speed": False também.
                    for d in detections:
                        d["speed_kmh"] = 0.0
                        d.pop("is_speed_violation", None)
                        d.pop("display_label", None)
                        if d.get("category") == "speed_violation":
                            d["category"] = "vehicle"

                # ── Eventos de circulação com sentido na linha virtual ───────────
                fh, fw = frame.shape[:2]
                key_line = (tuple(current_line_coords), fw, fh)
                if key_line != crossing_key:
                    crossing_key = key_line
                    try:
                        ln = VirtualLine.from_normalized("linha", current_line_coords, fw, fh)
                        ln = VirtualLine(ln.name, ln.p1, ln.p2, image_direction_labels(ln.p1, ln.p2))
                        crossing = LineCrossingDetector([ln], classes=LINE_EVENT_CLASSES)
                    except ValueError:
                        crossing = None            # linha degenerada (P1 = P2)
                cam_stable = motion_guard.is_stable(frame, [d["bbox"] for d in detections if d.get("bbox")])
                new_line_events = []
                if crossing is not None:
                    if cam_stable:
                        new_line_events = crossing.update(detections, fw, fh, frame_idx, frame_time if is_file else frame_time - wall_start)
                    else:
                        crossing.reset_positions()
                new_event_dicts, wrong_way_dets = [], []
                for ev in new_line_events:
                    evd = ev.as_dict()
                    evd["infracao"] = _wrong_way(ev.direction, allowed_dir, crossing)
                    evd["sentido_permitido"] = allowed_dir if evd["infracao"] else None
                    new_event_dicts.append(evd)
                    if evd["infracao"]:
                        wrong_way_ids.add(ev.track_id)
                        det_ev = next((d for d in detections if d.get("track_id") == ev.track_id), None)
                        if det_ev is not None:
                            wrong_way_dets.append({**det_ev, "label": ev.label, "category": "wrong_way_violation",
                                                   "source_model": "line-wrong-way"})
                with _state_lock:
                    wrong_way_total = st.get("wrong_way_count", 0) + sum(e["infracao"] for e in new_event_dicts)

                # ── Capacete: motos rastreadas avaliadas pelo helmet.onnx ─────────
                helmet_dets = []
                if helmet is not None:
                    for d in helmet.update(frame, detections, frame_idx):
                        helmet_dets.append({**d, "label": "BikesNoHelmets", "category": "helmet_violation",
                                            "source_model": "helmet-live"})
                if seatbelt is not None:
                    for d in seatbelt.update(frame, detections, frame_idx):
                        helmet_dets.append({**d, "label": "person_without_seatbelt", "category": "seatbelt_violation",
                                            "source_model": "seatbelt-live"})
                if phone is not None:
                    try:
                        phone_new = phone.update(frame, detections, frame_idx,
                                                 frame_time if is_file else frame_time - wall_start,
                                                 camera_stable=cam_stable)
                    except Exception as e:           # experimental: nunca derruba o laço
                        logger.warning("[LIVE-PHONE] %s", e)
                        phone_new = []
                    for d in phone_new:
                        helmet_dets.append({**d, "label": "driver_phone", "category": "phone_violation",
                                            "source_model": "phone-live"})

                # ── Regras de zona (calçada, faixa, estacionamento) e lotação da moto ──
                zkey = (repr(zones_cfg), repr(lines_cfg), repr(sorted(zone_params_cfg.items())))
                if zkey != zone_key:
                    zone_engine = _build_zone_engine(zones_cfg, zone_params_cfg, zone_engine, lines_cfg)
                    zone_key = zkey                # só depois de construir: falha tenta de novo no próximo quadro
                zone_dets, new_zone_events, late_dets = [], [], []
                for zev in zone_engine.update(detections, frame_idx, frame_time if is_file else frame_time - wall_start,
                                              camera_stable=cam_stable, frame=frame):
                    new_zone_events.append(zev.as_dict())
                    det_z = next((d for d in detections if d.get("track_id") == zev.track_id), None)
                    if det_z is None and zev.bbox:
                        # confirmado depois que o veículo saiu do quadro: a evidência é a última caixa
                        # no quadro em que ele foi visto (o atual mostraria a rua vazia)
                        late = {"track_id": zev.track_id, "bbox": list(zev.bbox), "confidence": zev.confidence or 0.0,
                                "label": zev.label, "category": zev.category, "source_model": "zone-rules"}
                        if zev.seen_frame is not None:
                            late_dets.append((late, zev.seen_frame))
                        continue
                    if det_z is not None:
                        zone_dets.append({**det_z, "label": zev.label, "category": zev.category,
                                          "source_model": "zone-rules"})

                # Anotações visuais (desenha bounding boxes + velocidade km/h + IDs + Linha de Contagem Virtuais)
                annotated = _draw_detections(frame.copy(), detections, tracker=tracker, line_coords=current_line_coords)
                _draw_line_events_overlay(annotated, crossing, cam_stable, detections, wrong_way_ids,
                                          allowed_dir, wrong_way_total)
                if helmet is not None:
                    helmet.draw(annotated, detections)
                if seatbelt is not None:
                    seatbelt.draw(annotated, detections)
                if phone is not None:
                    phone.draw(annotated, detections)
                _draw_zones(annotated, zone_engine, detections, cam_stable)

                # ── Painel de infrações (ao lado da câmera) ─────────────────────
                new_infr = list(wrong_way_dets) + list(helmet_dets) + list(zone_dets)
                for d in detections:
                    tid = d.get("track_id")
                    if d.get("is_speed_violation") and tid is not None and tid not in speed_ids:
                        speed_ids.add(tid)
                        new_infr.append({**d, "category": "speed_violation"})
                if len(speed_ids) > 5000:
                    speed_ids.clear()
                if new_infr or late_dets:
                    items = []
                    with _state_lock:
                        seq = st.get("infractions_seq", 0)
                    for d in new_infr:
                        if d.get("category") not in INFRACTION_LABELS:
                            continue
                        seq += 1
                        items.append(_infraction_item(d, frame, seq))   # recorte sem caixas/rótulos
                    for d, seen in late_dets:
                        seq += 1
                        items.append(_infraction_item(d, seen, seq))
                    if items:
                        with _state_lock:
                            if mine():
                                st["infractions_seq"] = seq
                                st["infractions"] = (st.get("infractions", []) + items)[-INFRACTIONS_MAX:]
                                counts = dict(st.get("infraction_counts", {}))
                                for it in items:
                                    counts[it["categoria"]] = counts.get(it["categoria"], 0) + 1
                                st["infraction_counts"] = counts
                mon = _monitored(not (is_file or no_speed), helmet is not None, seatbelt is not None,
                                 phone is not None, allowed_dir, zones_cfg, lines_cfg)
                with _state_lock:
                    if mine():
                        st["monitored"] = mon

                # ── Salva no banco de dados ──────────────────────────────────────
                SAVE_COOLDOWN_S = 3.0
                SAVE_CATEGORIES = {"vehicle", "car", "bus", "truck", "motorcycle",
                                   "person", "bicycle", "speed_violation",
                                   "helmet_violation", "no_helmet"}

                now_save = frame_time
                to_save = []
                for d in detections:
                    cat = d.get("category", "other")
                    if cat not in SAVE_CATEGORIES:
                        continue

                    tid = d.get("track_id")
                    key = tid if tid is not None else d.get("label", "det")

                    is_critical = (
                        d.get("is_speed_violation")
                        or d.get("just_crossed")
                        or cat in {"speed_violation", "helmet_violation", "no_helmet"}
                    )

                    if is_critical:
                        to_save.append(d)
                        _last_saved_time[key] = now_save
                    elif now_save - _last_saved_time.get(key, 0) >= SAVE_COOLDOWN_S:
                        to_save.append(d)
                        _last_saved_time[key] = now_save

                # Contramão: um registro por infração, com o snapshot do frame do cruzamento
                to_save.extend(wrong_way_dets)
                # Sem capacete: um registro por moto, com o snapshot do frame da decisão
                to_save.extend(helmet_dets)
                # Regras de zona: um registro por (infração, objeto)
                to_save.extend(zone_dets)

                if to_save and persist:
                    # Gravação em thread separada (JPEG + SQLite custavam ~20% do laço).
                    # Fila limitada: se encher, o laço espera; nenhum registro é descartado.
                    persist_q.put((annotated, frame, to_save, camera_id))
                if persist:
                    for d, seen in late_dets:        # snapshot do quadro em que o veículo foi visto
                        ann = seen.copy()
                        hh, ww = ann.shape[:2]
                        x1, y1, x2, y2 = (float(v) for v in d["bbox"])
                        if max(x1, y1, x2, y2) <= 1.0:
                            x1, x2, y1, y2 = x1 * ww, x2 * ww, y1 * hh, y2 * hh
                        cv2.rectangle(ann, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
                        persist_q.put((ann, seen, [d], camera_id))

                # Codifica como JPEG base64 a imagem que vai para o navegador. Ela é reduzida
                # (LIVE_STREAM_MAX_WIDTH): pelo site (Vercel → Tailscale) passam ~300 KB/s, e o quadro
                # de 1280 px (~280 KB em base64) chegava a ~1 quadro/s. A detecção e as evidências
                # gravadas continuam na resolução cheia.
                ret2, buf = cv2.imencode(".jpg", _stream_view(annotated), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if not ret2:
                    continue
                b64 = base64.b64encode(buf).decode("ascii")

                # Atualiza FPS a cada segundo
                now = time.time()
                elapsed = now - fps_start
                if elapsed >= 1.0:
                    fps_val = fps_counter / elapsed
                    fps_counter = 0
                    fps_start = now
                else:
                    fps_val = st.get("fps", 0.0)

                with _state_lock:
                    if not mine():
                        break
                    st["frames_processed"] = frame_idx
                    st["frames_skipped"] = frames_skipped
                    st["total_detections_live"] += len(detections)
                    st["vehicle_count_live"] = tracker.unique_vehicle_count
                    if new_event_dicts:
                        st["line_events"] = (st["line_events"] + new_event_dicts)[-LINE_EVENTS_MAX:]
                    st["wrong_way_count"] = wrong_way_total
                    if helmet is not None:
                        st["helmet_counts"] = helmet.counts()
                    if seatbelt is not None:
                        st["seatbelt_counts"] = seatbelt.counts()
                    if phone is not None:
                        st["phone_counts"] = phone.counts()
                    st["zone_counts"] = zone_engine.counts()
                    if new_zone_events:
                        st["zone_events"] = (st["zone_events"] + new_zone_events)[-ZONE_EVENTS_MAX:]
                    if crossing is not None:
                        st["line_direction_counts"] = _direction_counts(crossing)
                    st["camera_stable"] = cam_stable
                    st["camera_unstable_ratio"] = round(motion_guard.unstable_ratio, 3)
                    st["fps"] = round(fps_val, 1)
                    st["resolution"] = f"{frame.shape[1]}x{frame.shape[0]}"
                    st["last_frame_b64"] = b64
                    st["last_detections"] = [
                        {
                            "label": f"{d.get('display_label') or d.get('label', '?')} #{d.get('track_id', '')}",
                            "category": d.get("category", "other"),
                            "confidence": round(d.get("confidence", 0.0) * 100),
                            "track_id": d.get("track_id"),
                            "speed_kmh": d.get("speed_kmh", 0.0),
                            "is_speed_violation": d.get("is_speed_violation", False),
                        }
                        for d in detections
                    ]

            except Exception as e:
                logger.error("[LIVE] Erro no loop: %s", e)
                time.sleep(0.5)
    finally:
        if cap is not None:
            cap.release()
        persist_q.put(None)           # termina de gravar o que ficou na fila antes de encerrar
        persist_thread.join(timeout=60)
        with _state_lock:
            # Garante que o estado não fique preso como "running" se a thread morrer.
            if mine():
                st["running"] = False
            if st.get("public_session") and _public_sessions.get(camera_id) is st:
                _public_sessions.pop(camera_id, None)
                for k in [k for k, c in _visitor_cam.items() if c == camera_id]:
                    _visitor_cam.pop(k, None)
        logger.info("[LIVE] Loop encerrado: camera=%s", camera_id)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/cameras")
def list_cameras(request: Request):
    """Retorna as câmeras pré-configuradas disponíveis (visitante: só as públicas)."""
    if _visitor(request):   # só câmeras reais e públicas; a sintética confundiria quem está testando
        with _state_lock:
            abertas = {k for k, st in _public_sessions.items() if st["running"]}
        return {"cameras": [{"id": k, "label": _visitor_label(v["label"]), "description": v["description"],
                             "open": k in abertas}
                            for k, v in PUBLIC_CAMERAS.items() if v["url"] != "synthetic"]}
    cams = _available_cameras()
    return {"cameras": [
        {"id": k, "label": v["label"], "description": v["description"]}
        for k, v in cams.items()
        if settings.ALLOW_SYNTHETIC_DEMO or v["url"] != "synthetic"
    ]}


@router.post("/start")
def start_live(request: Request, camera_id: str = "demo_synthetic", realtime: Optional[bool] = None):
    """Inicia o processamento ao vivo de uma câmera."""
    global _live_state

    visitor = _visitor(request)
    cameras = ({k: v for k, v in PUBLIC_CAMERAS.items() if v["url"] != "synthetic"} if visitor
               else _available_cameras())
    cam_cfg = cameras.get(camera_id)
    if cam_cfg and cam_cfg["url"] == "synthetic" and not settings.ALLOW_SYNTHETIC_DEMO:
        return JSONResponse(
            status_code=403,
            content={"detail": "Fonte sintética desabilitada (ALLOW_SYNTHETIC_DEMO=false)."},
        )

    if visitor:
        return _start_public_session(request, camera_id, cam_cfg)

    # A thread da sessão anterior pode estar terminando um quadro: espera um pouco antes de abrir outra
    with _state_lock:
        old = _live_state.get("thread")
        old_running = _live_state["running"]
    if isinstance(old, _REAL_THREAD) and not old_running and old.is_alive():
        old.join(timeout=5)
        if old.is_alive():
            return JSONResponse(status_code=409, content={
                "detail": "A sessão anterior ainda está encerrando. Tente de novo em alguns segundos.",
                "code": "busy"})

    with _state_lock:
        if _live_state["running"]:
            current = _live_state.get("camera_id")
            if current == camera_id:
                if not visitor and _live_state.get("started_by_role") == "visitante":
                    # a equipe assume a câmera aberta por um visitante: volta a gravar e sem limite
                    _live_state["started_by_role"] = _role(request)
                    _live_state["persist"] = True
                    return {"status": "taken_over", "camera_id": camera_id, "label": _live_state.get("camera_label")}
                return {"status": "already_running", "camera_id": camera_id, "label": _live_state.get("camera_label")}
            if visitor:
                return JSONResponse(status_code=409, content={
                    "detail": "Outra câmera está em uso agora. Aguarde alguns minutos e tente de novo.",
                    "code": "busy"})
            return JSONResponse(status_code=409, content={"detail": f"Câmera '{current}' já está em processamento. Pare primeiro."})

        cam = cam_cfg
        if not cam:
            return JSONResponse(status_code=404, content={"detail": f"Câmera '{camera_id}' não encontrada."})

        _live_state.update({
            "running": True,
            "camera_id": camera_id,
            "camera_label": cam["label"],
            "url": cam["url"],
            "started_at": time.time(),
            "frames_processed": 0,
            "total_detections_live": 0,
            "vehicle_count_live": 0,
            "resolution": "640x480",
            "fps": 0.0,
            "last_frame_b64": None,
            "last_detections": [],
            "error": None,
            "finished": False,
            "video_total_frames": 0,
            "line_events": [],
            "line_direction_counts": {},
            "camera_stable": True,
            "camera_unstable_ratio": 0.0,
            "wrong_way_count": 0,          # allowed_direction é mantido entre sessões
            "helmet_counts": {},
            "seatbelt_counts": {},
            "phone_counts": {},
            "zone_counts": {},
            "zone_events": [],
            "infractions": [],
            "infraction_counts": {},
            "infractions_seq": 0,
            "monitored": [],
            "frames_skipped": 0,
            # Vídeo gravado: pular quadros para tocar em tempo real (painel: "Tempo real").
            # Sem o parâmetro, vale VIDEO_DROP_FRAMES (padrão: processa todos os quadros).
            "drop_frames": settings.VIDEO_DROP_FRAMES if realtime is None else bool(realtime),
            "started_by_role": _role(request),
            "started_by_session": _session_key(request),
            "session": _live_state.get("session", 0) + 1,
            "persist": not visitor,        # teste de visitante não entra nos dados do TCC
        })
        saved = _load_zones_file().get(camera_id)
        if camera_id in PUBLIC_CAMERAS:
            # Câmera pública: linha e regras padrão dela, nunca as da sessão anterior. Guarda antes
            # a configuração da equipe (vídeos/RTSP) para devolvê-la quando voltarem a uma câmera
            # própria: o que um visitante abre não pode mudar as regras dos dados do TCC.
            if not _live_state.get("cfg_is_public"):
                _live_state["team_cfg"] = copy.deepcopy({k: _live_state.get(k) for k in _TEAM_CFG_KEYS})
            _live_state["cfg_is_public"] = True
            if saved is None:
                saved = copy.deepcopy(PUBLIC_CAMERAS[camera_id].get("rules") or {})
            _live_state["line_coords"] = list(PUBLIC_CAMERAS[camera_id].get("line") or [0.0, 0.5, 1.0, 0.5])
        elif _live_state.get("cfg_is_public"):
            stash = _live_state.pop("team_cfg", None) or {}
            _live_state.update({"line_coords": [0.0, 0.5, 1.0, 0.5], "zones": [], "rule_lines": [],
                                "zone_params": {}})
            _live_state.update({k: v for k, v in stash.items() if v is not None})
            _live_state["cfg_is_public"] = False
        if saved is not None:            # zonas salvas para esta câmera; senão mantém as atuais
            _live_state["zones"] = list(saved.get("zones", []))
            _live_state["rule_lines"] = list(saved.get("lines", []))
            _live_state["zone_params"] = dict(saved.get("params", {}))

    t = threading.Thread(
        target=_live_processing_loop,
        args=(cam["url"], camera_id),
        daemon=True,
        name=f"live-{camera_id}",
    )
    with _state_lock:
        _live_state["thread"] = t
    t.start()

    logger.info("[LIVE] Iniciado: camera_id=%s", camera_id)
    return {"status": "started", "camera_id": camera_id, "label": cam["label"]}


def _start_public_session(request: Request, camera_id: str, cam: Optional[dict]):
    """Visitante abre (ou passa a assistir) uma câmera pública em sessão própria."""
    key = _session_key(request)
    if camera_id not in PUBLIC_CAMERAS or not cam:      # nunca revela vídeos gravados nem outras fontes
        return JSONResponse(status_code=404, content={"detail": f"Câmera '{camera_id}' não encontrada."})
    with _state_lock:
        old = _public_sessions.get(camera_id)
        old_t = old.get("thread") if old is not None and not old["running"] else None
    if isinstance(old_t, _REAL_THREAD) and old_t.is_alive():
        old_t.join(timeout=5)                            # a sessão anterior desta câmera ainda está fechando
        if old_t.is_alive():
            return JSONResponse(status_code=409, content={
                "detail": "Esta câmera está terminando de fechar. Tente de novo em alguns segundos.", "code": "busy"})
    with _state_lock:
        if _live_state["running"] and _live_state.get("camera_id") == camera_id:
            _leave(key)                        # a equipe já transmite esta câmera: assiste à dela
            return {"status": "already_running", "camera_id": camera_id,
                    "label": _visitor_label(_live_state.get("camera_label") or ""), "opened_by_me": False}
        cur = _public_sessions.get(camera_id)
        if cur is not None and cur["running"]:
            if _visitor_cam.get(key or "") != camera_id:
                _leave(key)
                _visitor_cam[key or ""] = camera_id
            _touch(cur, request)
            return {"status": "already_running", "camera_id": camera_id, "label": cur.get("camera_label"),
                    "opened_by_me": cur.get("started_by_session") == key}
        prev = _visitor_cam.get(key or "")
        _leave(key)
        # Trocar de câmera libera a vaga da anterior (se ficou vazia), mesmo com a thread dela ainda fechando
        active = [s for cid, s in _public_sessions.items()
                  if s["running"] or (cid != prev and isinstance(s.get("thread"), _REAL_THREAD)
                                      and s["thread"].is_alive())]
        if len(active) >= settings.DEMO_LIVE_MAX_SESSIONS:
            nomes = ", ".join(_visitor_label(s.get("camera_label") or "") for s in active if s["running"])
            nomes = nomes or "algumas ainda terminando de fechar"
            return JSONResponse(status_code=409, content={
                "detail": (f"As {len(active)} câmeras de teste já estão abertas ({nomes}). Escolha uma delas "
                           "para assistir junto ou tente de novo em alguns minutos."),
                "code": "busy", "in_use": [s.get("camera_id") for s in active]})
        st = copy.deepcopy(_BASE_STATE)
        st.update({
            "running": True, "camera_id": camera_id, "camera_label": _visitor_label(cam["label"]),
            "url": cam["url"], "started_at": time.time(), "drop_frames": False,
            "started_by_role": "visitante", "started_by_session": key, "session": 1,
            "persist": False, "public_session": True, "viewers": {key: time.time()} if key else {},
        })
        saved = _load_zones_file().get(camera_id)
        if saved is None:
            saved = copy.deepcopy(PUBLIC_CAMERAS.get(camera_id, {}).get("rules") or {})
        st["line_coords"] = list(PUBLIC_CAMERAS.get(camera_id, {}).get("line") or [0.0, 0.5, 1.0, 0.5])
        st["zones"] = list(saved.get("zones", []))
        st["rule_lines"] = list(saved.get("lines", []))
        st["zone_params"] = dict(saved.get("params", {}))
        _public_sessions[camera_id] = st
        if key:
            _visitor_cam[key] = camera_id
        t = threading.Thread(target=_live_processing_loop, args=(cam["url"], camera_id, st),
                             daemon=True, name=f"live-public-{camera_id}")
        st["thread"] = t
        n_open = sum(1 for s in _public_sessions.values() if s["running"])
    t.start()
    logger.info("[LIVE] Câmera pública aberta por visitante: %s (%d abertas)", camera_id, n_open)
    return {"status": "started", "camera_id": camera_id, "label": st["camera_label"], "opened_by_me": True}


@router.post("/line")
def update_line_config(req: LineConfigRequest):
    """Atualiza as coordenadas da linha de contagem virtual em tempo real sem parar a câmera."""
    global _live_state
    with _state_lock:
        _live_state["line_coords"] = [req.x1, req.y1, req.x2, req.y2]

    logger.info(f"[LIVE] Linha de contagem atualizada: P1=({req.x1:.2f}, {req.y1:.2f}) -> P2=({req.x2:.2f}, {req.y2:.2f})")
    return {
        "status": "updated",
        "line_coords": [req.x1, req.y1, req.x2, req.y2]
    }


@router.post("/speed")
def update_speed_config(req: SpeedConfigRequest):
    """Atualiza a velocidade máxima permitida (a escala vem do tamanho de cada veículo)."""
    global _live_state
    with _state_lock:
        _live_state["max_speed"] = req.max_speed

    logger.info(f"[RADAR] Configuração atualizada: Vmax={req.max_speed}km/h")
    return {"status": "updated", "max_speed": req.max_speed}


@router.post("/stop")
def stop_live(request: Request):
    """Para o processamento ao vivo. Visitante sai da câmera pública que assiste (fecha se ficar vazia)."""
    with _state_lock:
        if _visitor(request) and _leave(_session_key(request)):
            return {"status": "stopped"}
        if not _live_state["running"]:
            return {"status": "not_running"}
        if _visitor(request) and _live_state.get("started_by_role") != "visitante":
            return JSONResponse(status_code=403, content={
                "detail": "Esta câmera foi aberta pela equipe e não pode ser parada no acesso de teste.",
                "code": "forbidden"})
        if _visitor(request) and _live_state.get("started_by_session") != _session_key(request):
            return JSONResponse(status_code=403, content={
                "detail": "Outra pessoa abriu esta câmera; só ela pode fechá-la.", "code": "forbidden"})
        _live_state["running"] = False

    logger.info("[LIVE] Parado pelo usuário.")
    return {"status": "stopped"}


@router.get("/status")
def live_status(request: Request = None):   # None: chamada direta (testes)
    """Retorna estado atual da câmera ao vivo e métricas."""
    with _state_lock:
        s = _live_state
        mine_pub = _visitor_state(request) if _visitor(request) else None
        if mine_pub is not None:
            s = mine_pub
            _touch(s, request)
        elif _visitor(request) and not _visitor_can_see_current():
            # vídeo gravado em processamento: o visitante só sabe que está ocupado
            return {"running": False, "busy": bool(s["running"]), "camera_id": None, "camera_label": None}
        opened_by_me = bool(s.get("started_by_session")) and s.get("started_by_session") == _session_key(request)
        uptime = round(time.time() - s["started_at"], 1) if s["started_at"] and s["running"] else 0
        return {
            "running": s["running"],
            "camera_id": s["camera_id"],
            "camera_label": s["camera_label"],
            "frames_processed": s["frames_processed"],
            "total_detections_live": s["total_detections_live"],
            "vehicle_count_live": s.get("vehicle_count_live", 0),
            "resolution": s.get("resolution", "640x480"),
            "fps": s["fps"],
            "uptime_seconds": uptime,
            "error": s["error"],
            "finished": s.get("finished", False),
            "video_total_frames": s.get("video_total_frames", 0),
            "line_direction_counts": dict(s.get("line_direction_counts", {})),
            "line_events_total": len(s.get("line_events", [])),
            "camera_stable": s.get("camera_stable", True),
            "camera_unstable_ratio": s.get("camera_unstable_ratio", 0.0),
            "allowed_direction": s.get("allowed_direction"),
            "wrong_way_count": s.get("wrong_way_count", 0),
            "helmet_enabled": s.get("helmet_enabled", False),
            "helmet_counts": dict(s.get("helmet_counts", {})),
            "seatbelt_enabled": s.get("seatbelt_enabled", False),
            "seatbelt_counts": dict(s.get("seatbelt_counts", {})),
            "phone_enabled": s.get("phone_enabled", False),
            "phone_counts": dict(s.get("phone_counts", {})),
            "zones": list(s.get("zones", [])),
            "rule_lines": list(s.get("rule_lines", [])),
            "zone_counts": dict(s.get("zone_counts", {})),
            "frames_skipped": s.get("frames_skipped", 0),
            "drop_frames": s.get("drop_frames", False),
            "opened_by_me": opened_by_me,
            "infractions": list(s.get("infractions", [])),
            "infr_session": f'{s.get("session")}:{s.get("started_at")}',
            "infraction_counts": dict(s.get("infraction_counts", {})),
            "monitored": list(s.get("monitored", [])),
            "infraction_labels": INFRACTION_LABELS,
        }


@router.get("/zones")
def get_zones(camera_id: Optional[str] = None):
    """Zonas configuradas (sessão atual ou as salvas para camera_id) e parâmetros das regras."""
    from dataclasses import asdict
    with _state_lock:
        cur_cam = _live_state.get("camera_id")
        zones = list(_live_state.get("zones", []))
        lines = list(_live_state.get("rule_lines", []))
        params = dict(_live_state.get("zone_params", {}))
        events = list(_live_state.get("zone_events", []))
        counts = dict(_live_state.get("zone_counts", {}))
    if camera_id and camera_id != cur_cam:
        saved = _load_zones_file().get(camera_id, {})
        zones, lines, params = saved.get("zones", []), saved.get("lines", []), saved.get("params", {})
        events, counts = [], {}
    defaults = asdict(ZoneRuleParams())
    return {"camera_id": camera_id or cur_cam, "zones": zones, "lines": lines, "params": {**defaults, **params},
            "custom_params": params,
            "kinds": {k: ZONE_KIND_LABELS[k] for k in ZONE_KINDS},
            "line_kinds": {k: RULE_LINE_KIND_LABELS[k] for k in RULE_LINE_KINDS},
            "categories": list(ZONE_CATEGORIES),
            "counts": counts, "events": events,
            "observacao": "Regras de zona só valem com câmera fixa; eventos são suspeitas para validação humana."}


@router.post("/zones")
def update_zones(req: ZonesConfigRequest):
    """Define as zonas (polígonos normalizados) e salva em validacao/zonas.json para a câmera."""
    zones = []
    for z in req.zones:
        try:
            zones.append(Zone.from_dict(z.model_dump()).as_dict())
        except (ValueError, TypeError, OverflowError) as e:
            return JSONResponse(status_code=422, content={"detail": str(e)})
    lines = None
    if req.lines is not None:
        lines = []
        for ln in req.lines:
            try:
                lines.append(RuleLine.from_dict(ln.model_dump()).as_dict())
            except (ValueError, TypeError, OverflowError) as e:
                return JSONResponse(status_code=422, content={"detail": str(e)})
        if len({ln["name"] for ln in lines}) != len(lines):
            return JSONResponse(status_code=422, content={"detail": "Nomes de linha repetidos."})
    known = ZoneRuleParams.__dataclass_fields__
    params = {k: v for k, v in (req.params or {}).items() if k in known}
    bad = sorted(set(req.params or {}) - set(known))
    if bad:
        return JSONResponse(status_code=422, content={"detail": f"Parâmetros desconhecidos: {bad}"})
    try:
        ZoneRuleParams(**params)
    except (TypeError, ValueError) as e:
        return JSONResponse(status_code=422, content={"detail": str(e)})
    with _state_lock:
        cam = req.camera_id or _live_state.get("camera_id")
        is_current = req.camera_id is None or req.camera_id == _live_state.get("camera_id")
        if lines is None:          # não enviou linhas: mantém as existentes
            lines = (list(_live_state.get("rule_lines", [])) if is_current
                     else _load_zones_file().get(cam or "", {}).get("lines", []))
        if is_current:
            _live_state["zones"] = zones
            _live_state["rule_lines"] = lines
            _live_state["zone_params"] = params
    if cam:
        _save_zones_file(cam, zones, params, lines)
    logger.info("[LIVE] %d zona(s) e %d linha(s) de regra para %s", len(zones), len(lines), cam or "(sem câmera)")
    return {"status": "updated", "camera_id": cam, "zones": zones, "lines": lines, "params": params,
            "saved": bool(cam)}


@router.post("/direction")
def update_direction_config(req: DirectionConfigRequest):
    """Define o sentido permitido na linha; cruzamentos no sentido oposto viram infração (contramão)."""
    allowed = (req.allowed or "").strip() or None
    if allowed is not None and allowed not in DIRECTION_CHOICES:
        return JSONResponse(status_code=422, content={
            "detail": f"Sentido inválido: '{allowed}'. Use um de {list(DIRECTION_CHOICES)} ou vazio."})
    with _state_lock:
        _live_state["allowed_direction"] = allowed
    logger.info("[LIVE] Sentido permitido: %s", allowed or "(sem regra)")
    return {"status": "updated", "allowed_direction": allowed}


@router.get("/line-events")
def live_line_events(format: str = "json"):
    """Eventos de circulação (linha virtual, com sentido) da sessão Live atual ou da última.

    Não indicam infração. format=csv devolve um CSV para a planilha de validação.
    """
    with _state_lock:
        events = list(_live_state.get("line_events", []))
        camera_id = _live_state.get("camera_id")
        counts = dict(_live_state.get("line_direction_counts", {}))
        unstable = _live_state.get("camera_unstable_ratio", 0.0)
        allowed = _live_state.get("allowed_direction")
        wrong_way = _live_state.get("wrong_way_count", 0)
    if format == "csv":
        import csv
        import io
        from fastapi.responses import Response
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=["camera_id", "linha", "track_id", "classe", "sentido", "frame", "tempo_s",
                                             "infracao", "sentido_permitido"], extrasaction="ignore")
        wr.writeheader()
        for ev in events:
            wr.writerow({"camera_id": camera_id, **ev,
                         "infracao": "contramao" if ev.get("infracao") else "",
                         "sentido_permitido": ev.get("sentido_permitido") or ""})
        name = "eventos_linha_" + "".join(c if c.isalnum() else "_" for c in (camera_id or "live")) + ".csv"
        return Response(buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})
    return {"camera_id": camera_id, "events": events, "counts": counts,
            "camera_unstable_ratio": unstable,
            "allowed_direction": allowed, "wrong_way_count": wrong_way,
            "observacao": ("Infração = cruzamento no sentido oposto ao permitido (contramão), "
                           "válido só com câmera parada e sentido configurado corretamente."
                           if allowed else "Sem sentido permitido definido: eventos de circulação, sem infração.")}


@router.post("/stream-ticket")
def live_stream_ticket(request: Request):
    """URL do stream direto pelo túnel (a Vercel segura o SSE). url=None: use /api/live/stream."""
    from core import stream_ticket
    origin = stream_ticket.direct_origin({k.lower(): v for k, v in request.headers.items()})
    token = request.cookies.get(settings.AUTH_COOKIE_NAME)
    if not origin or not token:
        return {"url": None}
    return {"url": f"{origin}{stream_ticket.STREAM_PATH}?ticket={stream_ticket.issue(token)}"}


@router.get("/stream")
async def live_stream(request: Request):
    """
    SSE: envia a cada frame disponível um evento JSON com:
      - frame: JPEG em base64
      - detections: lista de {label, category, confidence}
      - fps, frames_processed, total_detections_live, vehicle_count_live, resolution
    """
    from core.auth_middleware import session_still_valid
    session_token = request.cookies.get(settings.AUTH_COOKIE_NAME)
    visitor = _visitor(request)
    with _state_lock:
        pub = _visitor_state(request) if visitor else None
    st = pub if pub is not None else _live_state

    async def event_generator() -> AsyncGenerator[str, None]:
        last_frame_sent = None
        last_infr = 0                  # última infração já enviada a este navegador
        infr_session = None            # sessão (início) a que last_infr se refere
        next_session_check = time.monotonic() + 30
        while True:
            await asyncio.sleep(0.03)  # ~33 Hz: antes era 10 Hz, o que limitava a exibição a 10 fps
            if time.monotonic() >= next_session_check:
                # Logout/desativação encerram o stream (ele não passa de novo pelo middleware)
                next_session_check = time.monotonic() + 30
                if not await anyio.to_thread.run_sync(session_still_valid, session_token):
                    return

            with _state_lock:
                hidden = visitor and pub is None and not _visitor_can_see_current()
                left = pub is not None and _visitor_cam.get(_session_key(request) or "") != pub.get("camera_id")
                if pub is not None and not left:
                    _touch(pub, request)
                running = st["running"]
                b64 = st["last_frame_b64"]
                dets = st["last_detections"]
                fps = st["fps"]
                frames = st["frames_processed"]
                total_dets = st["total_detections_live"]
                v_count = st.get("vehicle_count_live", 0)
                res = st.get("resolution", "640x480")
                dir_counts = dict(st.get("line_direction_counts", {}))
                cam_stable = st.get("camera_stable", True)
                unstable_ratio = st.get("camera_unstable_ratio", 0.0)
                recent_line_events = st.get("line_events", [])[-5:]
                allowed_dir = st.get("allowed_direction")
                wrong_way = st.get("wrong_way_count", 0)
                helmet_enabled = st.get("helmet_enabled", False)
                helmet_counts = dict(st.get("helmet_counts", {}))
                seatbelt_enabled = st.get("seatbelt_enabled", False)
                seatbelt_counts = dict(st.get("seatbelt_counts", {}))
                zone_counts = dict(st.get("zone_counts", {}))
                zones_now = list(st.get("zones", []))
                lines_now = list(st.get("rule_lines", []))
                skipped = st.get("frames_skipped", 0)
                infr_seq = st.get("infractions_seq", 0)
                sess_mark = f'{st.get("session")}:{st.get("started_at")}'
                if sess_mark != infr_session:   # sessão nova (a contagem recomeçou)
                    infr_session, last_infr = sess_mark, 0
                infr_new = [i for i in st.get("infractions", []) if i["id"] > last_infr] if infr_seq != last_infr else []
                infr_counts = dict(st.get("infraction_counts", {}))
                monitored = list(st.get("monitored", []))

            if left:     # o visitante saiu desta câmera (ou trocou de câmera)
                yield "event: stopped\ndata: {}\n\n"
                break
            if hidden:   # vídeo gravado em processamento: o visitante não recebe nada dele
                yield "event: stopped\ndata: {\"busy\": true}\n\n"
                break

            if not running:
                # Encerra o SSE quando o processamento for parado ou morrer.
                import json
                with _state_lock:
                    payload = {
                        "error": st.get("error"),
                        "finished": st.get("finished", False),
                        "vehicle_count_live": st.get("vehicle_count_live", 0),
                        "frames_processed": st.get("frames_processed", 0),
                        "line_direction_counts": dict(st.get("line_direction_counts", {})),
                        "camera_unstable_ratio": st.get("camera_unstable_ratio", 0.0),
                        "allowed_direction": st.get("allowed_direction"),
                        "wrong_way_count": st.get("wrong_way_count", 0),
                        "helmet_enabled": st.get("helmet_enabled", False),
                        "helmet_counts": dict(st.get("helmet_counts", {})),
                        "seatbelt_enabled": st.get("seatbelt_enabled", False),
                        "seatbelt_counts": dict(st.get("seatbelt_counts", {})),
                        "zone_counts": dict(st.get("zone_counts", {})),
                        "frames_skipped": st.get("frames_skipped", 0),
                        "infraction_counts": dict(st.get("infraction_counts", {})),
                    }
                yield f"event: stopped\ndata: {json.dumps(payload)}\n\n"
                break

            if b64 is None or b64 == last_frame_sent:
                continue  # sem frame novo

            last_frame_sent = b64
            last_infr = max(last_infr, infr_seq)

            import json
            payload = json.dumps({
                "frame": b64,
                "detections": dets,
                "fps": fps,
                "frames_processed": frames,
                "total_detections_live": total_dets,
                "vehicle_count_live": v_count,
                "resolution": res,
                "line_direction_counts": dir_counts,
                "camera_stable": cam_stable,
                "camera_unstable_ratio": unstable_ratio,
                "line_events_recent": recent_line_events,
                "allowed_direction": allowed_dir,
                "wrong_way_count": wrong_way,
                "helmet_enabled": helmet_enabled,
                "helmet_counts": helmet_counts,
                "seatbelt_enabled": seatbelt_enabled,
                "seatbelt_counts": seatbelt_counts,
                "zone_counts": zone_counts,
                "zones": zones_now,
                "rule_lines": lines_now,
                "frames_skipped": skipped,
                "infractions_new": infr_new,
                "infr_session": infr_session,
                "infraction_counts": infr_counts,
                "monitored": monitored,
            })
            yield f"data: {payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            # Stream direto pelo túnel: a página está em outra origem; sem cookies (o ticket autentica)
            **({"Access-Control-Allow-Origin": "*"} if getattr(request.state, "via_ticket", False) else {}),
        },
    )
