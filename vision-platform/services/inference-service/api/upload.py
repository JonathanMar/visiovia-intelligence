"""
Endpoints de upload de mídia (imagens e vídeos) para processamento offline.

Fluxo:
  POST /api/upload/image           → processa uma imagem (apenas COCO)
  POST /api/upload/image/full      → processa imagem com pipeline completo (COCO + capacete + cinto)
  POST /api/upload/video           → processa um vídeo frame a frame (apenas COCO)
  GET  /api/upload/status          → status do processamento de vídeo
"""

from __future__ import annotations

import os
import re
import unicodedata
import uuid
import logging
import threading
import time
from typing import Optional
from pathlib import Path

import cv2
import numpy as np
from datetime import datetime

import anyio

from fastapi import APIRouter, UploadFile, File, HTTPException, Form, Query, Request
from fastapi.responses import JSONResponse

from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel
from infrastructure.storage.frame_storage import save_frame, generate_frame_id, save_original, save_gt_label
from infrastructure.detectors.coco_detector import COCODetector
from infrastructure.detectors.specialists import analyze_image
from infrastructure.detectors.plugins import is_plugin_source
from core.settings import settings
from core.input_safety import clean_text
from core.auth_middleware import current_user
from api import campus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/upload")

# Diretório para uploads
UPLOAD_DIR = os.environ.get("UPLOAD_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Estado global para processamento de vídeo
_video_processing_state: dict = {
    "running": False,
    "filename": None,
    "total_frames": 0,
    "processed_frames": 0,
    "current_frame": 0,
    "detections_count": 0,
    "error": None,
    "thread": None,
}
_video_state_lock = threading.Lock()


_coco_lock = threading.Lock()
_coco_cached = None


def _get_coco_detector():
    """COCODetector carregado uma vez (upload e lotes reutilizam a mesma sessão ONNX)."""
    global _coco_cached
    with _coco_lock:
        if _coco_cached is None or getattr(_coco_cached, "session", None) is None:
            try:
                _coco_cached = COCODetector()
            except Exception as e:
                logger.warning(f"[UPLOAD] COCO Detector indisponível: {e}")
                return None
        return _coco_cached


# Rótulos dos especialistas no desenho (verde = ok, vermelho = infração)
_DISPLAY_LABELS = {"BikesHelmets": "com capacete", "BikesNoHelmets": "SEM CAPACETE",
                   "person_with_seatbelt": "com cinto", "person_without_seatbelt": "SEM CINTO",
                   # classes do COCO em português (a fonte do OpenCV não desenha acentos)
                   "car": "carro", "motorcycle": "moto", "person": "pessoa", "truck": "caminhao",
                   "bus": "onibus", "bicycle": "bicicleta",
                   # regras de imagem parada (domain.zone_rules.still_image_rules)
                   "moto_overload": "MOTO COM 3+", "dog": "cachorro", "cat": "gato",
                   "phone_in_hand": "CELULAR AO VOLANTE?"}
_LABEL_COLORS = {"BikesHelmets": (0, 190, 0), "person_with_seatbelt": (0, 190, 0),
                 "BikesNoHelmets": (0, 0, 255), "person_without_seatbelt": (0, 0, 255),
                 "moto_overload": (0, 0, 255), "phone_in_hand": (0, 0, 255)}


def _ascii(text) -> str:
    """O cv2.putText só desenha ASCII: "Placa de contramão" vira "Placa de contramao"."""
    if not text:
        return ""
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")


def _draw_detections_on_frame(frame: np.ndarray, detections: list[dict], color_map: dict) -> np.ndarray:
    """Desenha bounding boxes no frame."""
    h, w = frame.shape[:2]
    annotated = frame.copy()
    
    for det in detections:
        raw_label = det.get("label", "?")
        label = _DISPLAY_LABELS.get(raw_label) or _ascii(det.get("display")) or raw_label
        category = det.get("category", "other")
        conf = det.get("confidence", 0.0)
        bbox = det.get("bbox", [0, 0, 1, 1])
        
        x1 = int(bbox[0] * w)
        y1 = int(bbox[1] * h)
        x2 = int(bbox[2] * w)
        y2 = int(bbox[3] * h)
        
        color = (_LABEL_COLORS.get(raw_label) or color_map.get(category)
                 or ((0, 0, 255) if category.endswith("_violation") else (0, 255, 0)))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if raw_label in _LABEL_COLORS else 2)
        cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        pb = det.get("phone_bbox")
        if pb and len(pb) == 4:                      # o celular dentro do lado do motorista
            cv2.rectangle(annotated, (int(pb[0] * w), int(pb[1] * h)), (int(pb[2] * w), int(pb[3] * h)), color, 2)
    
    return annotated


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
SPECIALIST_SOURCES = {"helmet", "seatbelt", "phone_still"}


def _is_specialist(source_model) -> bool:
    """Capacete, cinto, celular ou um modelo extra (plugin:<nome>)."""
    return source_model in SPECIALIST_SOURCES or is_plugin_source(source_model)

COLOR_MAP = {
    "vehicle": (255, 140, 0),
    "motorcycle": (0, 165, 255),
    "person": (200, 200, 200),   # cinza: verde fica só para "com capacete/cinto"
    "speed_violation": (0, 0, 255),
    "helmet_violation": (0, 0, 230),
    "seatbelt_violation": (0, 0, 200),
    "seatbelt_ok": (0, 200, 0),
    "illegal_parking_violation": (0, 0, 255),
    "sidewalk_violation": (0, 0, 255),
    "pedestrian_priority_violation": (0, 0, 255),
    "crosswalk_stop_violation": (0, 0, 255),
    "moto_overload_violation": (0, 0, 255),
    "animal": (180, 105, 255),   # rosa
    "animal_abandoned_violation": (0, 0, 255),
    "animal_transport_violation": (0, 0, 255),
    "phone_violation": (0, 0, 255),
    "forbidden_crossing_violation": (0, 0, 255),
    "stop_sign_violation": (0, 0, 255),
    "bike_lane_violation": (0, 0, 255),
    "bus_lane_violation": (0, 0, 255),
    "bus_stop_violation": (0, 0, 255),
    "intersection_block_violation": (0, 0, 255),
    "solid_line_violation": (0, 0, 255),
    "red_light_violation": (0, 0, 255),
}


def process_image_frame(frame: np.ndarray, camera_id: str, *, save_frames: bool = True,
                        full_pipeline: bool = False, only_specialists: bool = False,
                        gt_label_src: Optional[str] = None, with_preview: bool = True,
                        persist: bool = True, still_rules: bool = False, phone: bool = True,
                        phone_max_cars: int = 3) -> dict:
    """
    Detecta, desenha, salva snapshot + original (+ gabarito) e grava no banco.
    Usado pelo upload de uma imagem e pelo processamento em lote.

    only_specialists: grava só as detecções de capacete/cinto (o COCO entra só no desenho),
    útil para montar a fila de validação de infrações a partir de datasets.
    persist=False: só detecta e desenha (teste de visitante): nada vai para o disco nem para o banco.
    still_rules: aplica as regras que cabem numa imagem parada (moto com 3+).
    phone: procura celular ao volante (envio de imagem e teste); o lote de datasets desliga, porque
    as imagens são de capacete/cinto e o gabarito do dataset não serve para o celular.
    """
    h, w = frame.shape[:2]
    if w > 1920:
        frame = cv2.resize(frame, (1920, int(h * 1920 / w)))
        h, w = frame.shape[:2]

    detector = _get_coco_detector()
    if detector is None:
        raise HTTPException(status_code=503, detail="Detector não disponível")
    detections = detector.detect(frame)
    models = {"coco": True}
    if full_pipeline or only_specialists:
        specialist_dets, spec_models = analyze_image(frame, detections)
        phone_dets, phone_on = _still_phone(frame, detections, phone_max_cars) if phone else ([], False)
        detections = detections + specialist_dets + phone_dets
        models.update(spec_models)
        models["phone"] = phone_on

    if still_rules:
        from domain.zone_rules import still_image_rules
        detections = detections + still_image_rules(detections)

    # Animais detectados só servem às regras de animal: não entram no banco como objetos
    to_store = ([d for d in detections if _is_specialist(d.get("source_model"))] if only_specialists
                else [d for d in detections if d.get("category") != "animal"])
    if not persist:
        save_frames, to_store = False, []
    annotated = _draw_detections_on_frame(frame, detections, COLOR_MAP)

    saved_path = None
    if save_frames and (to_store or not only_specialists):
        saved_path = save_frame(annotated, generate_frame_id())
        save_original(frame, saved_path)
        save_gt_label(gt_label_src, saved_path)

    saved_count = 0
    if to_store:
        db = SessionLocal()
        try:
            for det in to_store:
                db.add(DetectionModel(
                    id=str(uuid.uuid4()),
                    label=det.get("label", "unknown"),
                    category=det.get("category"),
                    confidence=det.get("confidence", 0.0),
                    bbox=det.get("bbox", []),
                    camera_id=camera_id,
                    source_model=det.get("source_model") or "coco_upload",
                    frame_path=saved_path,
                ))
                saved_count += 1
            db.commit()
        except Exception as e:
            db.rollback()
            saved_count = 0
            logger.error(f"[UPLOAD] Erro ao salvar no DB: {e}")
        finally:
            db.close()

    result = {
        "camera_id": camera_id,
        "resolution": f"{w}x{h}",
        "detections_count": len(detections),
        "saved_count": saved_count,
        "full_pipeline": full_pipeline or only_specialists,
        "models": models,
        "detections": [
            {"label": d.get("label"), "category": d.get("category"),
             "confidence": round(d.get("confidence", 0) * 100, 1), "bbox": d.get("bbox"),
             **({"display": d["display"]} if d.get("display") else {})}   # rótulo de modelo extra
            for d in detections
        ],
    }
    if with_preview:
        import base64
        _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        result["preview"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
    return result


@router.post("/image")
async def upload_image(
    file: UploadFile = File(...),
    camera_id: str = Form(default="upload_image"),
    save_frames: bool = Form(default=True),
    full_pipeline: bool = Form(default=False),
    only_specialists: bool = Form(default=False),
):
    """
    Processa uma imagem e retorna as detecções.

    Sempre roda o COCO (veículos, motos, pessoas). Com full_pipeline=true roda também
    os modelos de capacete e cinto (imagem inteira + recortes das motos/veículos).
    Com only_specialists=true grava no banco só capacete/cinto (lotes de validação).
    """
    camera_id = clean_text(camera_id, "camera_id", 100) or "upload_image"
    if Path(file.filename).suffix.lower() not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"Formato não suportado. Use: {', '.join(sorted(IMAGE_EXTS))}")
    content = await file.read()
    frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Não foi possível decodificar a imagem")
    try:
        result = process_image_frame(frame, camera_id, save_frames=save_frames,
                                     full_pipeline=full_pipeline, only_specialists=only_specialists)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[UPLOAD] Erro na inferência: {e}")
        raise HTTPException(status_code=500, detail="Erro no processamento da imagem (detalhes no log do servidor).")
    return {"status": "success", "filename": file.filename, **result}


@router.post("/image/full")
async def upload_image_full_pipeline(
    file: UploadFile = File(...),
    camera_id: str = Form(default="upload_image_full"),
    save_frames: bool = Form(default=True),
):
    """Atalho: mesma rota de /image com capacete + cinto (full_pipeline=true)."""
    return await upload_image(file=file, camera_id=camera_id, save_frames=save_frames, full_pipeline=True)


def _process_video_background(filepath: str, camera_id: str, frame_skip: int = 1):
    """Thread background para processar vídeo (nunca deixa o estado preso em running)."""
    try:
        _process_video(filepath, camera_id, frame_skip)
    except Exception as e:
        logger.exception("[UPLOAD VIDEO] Falha no processamento")
        with _video_state_lock:
            _video_processing_state["error"] = f"Falha no processamento: {e}"
    finally:
        with _video_state_lock:
            _video_processing_state["running"] = False
        try:
            os.remove(filepath)      # o vídeo enviado é temporário
        except OSError:
            pass


VIOLATION_REPEAT_S = 2.0     # mesma infração no mesmo lugar dentro disso (tempo do vídeo) = mesma ocorrência
SEATBELT_REPEAT_S = 4.0      # cinto: comparado pelo carro, que some e volta no para-brisa (reflexo, ângulo)


def _enclosing_vehicle(bbox: list, found: list[dict]) -> Optional[list]:
    """Menor carro/caminhão/ônibus que contém o centro da caixa (None se nenhum)."""
    if len(bbox) != 4:
        return None
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    inside = [d["bbox"] for d in found if d.get("label") in ("car", "truck", "bus") and len(d.get("bbox") or []) == 4
              and d["bbox"][0] <= cx <= d["bbox"][2] and d["bbox"][1] <= cy <= d["bbox"][3]]
    return min(inside, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if inside else None


def _same_place(b: list, bbox: list) -> bool:
    """Mesma pessoa: caixas sobrepostas ou centro mais perto que o tamanho da caixa anterior."""
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    ix = max(0.0, min(b[2], bbox[2]) - max(b[0], bbox[0])); iy = max(0.0, min(b[3], bbox[3]) - max(b[1], bbox[1]))
    inter = ix * iy
    union = (b[2] - b[0]) * (b[3] - b[1]) + (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) - inter
    size = max(b[2] - b[0], b[3] - b[1], 1e-6)
    return (union > 0 and inter / union > 0.2) or np.hypot(cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2) < size


def _iou(a: list, b: list) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _same_car(a: list, b: list) -> bool:
    """Mesmo carro: sobreposição forte, ou centro a menos de meio lado menor do carro atual. Medido no
    vídeo predio_info_02 (carro se aproximando): entre detecções o centro anda até 0,49 do lado
    menor; dois carros lado a lado ficam a cerca de um lado inteiro."""
    side = max(min(b[2] - b[0], b[3] - b[1]), 1e-6)
    dist = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return _iou(a, b) > 0.5 or dist < 0.5 * side


def _repeat_violation(recent: list, cat: str, bbox: list, t: float, window: Optional[float] = None,
                      car: Optional[list] = None) -> bool:
    """True se a infração já foi gravada há pouco no mesmo lugar (sobreposição ou centro perto, já que
    a pessoa se move entre os quadros analisados). Atualiza a posição para seguir o movimento.

    Registro: [categoria, caixa da pessoa, instante, janela, caixa do carro ou None]. Com ``car``
    (cinto), também é a mesma ocorrência se o carro for o mesmo (``_same_car``): a caixa do motorista
    pula no para-brisa, a do carro não. O critério do carro é mais estrito que "perto da largura
    inteira", para dois carros lado a lado não virarem um."""
    window = VIOLATION_REPEAT_S if window is None else window
    recent[:] = [r for r in recent if t - r[2] <= r[3]]
    if len(bbox) != 4:
        return False
    for r in recent:
        if r[0] != cat or r[2] == t:      # do mesmo quadro: piloto e garupa são duas ocorrências
            continue
        if _same_place(r[1], bbox) or (car is not None and r[4] is not None and _same_car(r[4], car)):
            r[1], r[2], r[3] = list(bbox), t, max(r[3], window)
            if car is not None:
                r[4] = list(car)
            return True
    recent.append([cat, list(bbox), t, window, list(car) if car is not None else None])
    return False


def _still_phone(frame: np.ndarray, detections: list[dict], max_cars: int = 3) -> tuple[list[dict], bool]:
    """Celular ao volante numa foto (mesmo modelo do vídeo; só acerto forte). (suspeitas, modelo ligado)."""
    if not settings.VIDEO_PHONE:
        return [], False
    from infrastructure.detectors.phone_video import check_still, yolo_phone_infer
    infer = yolo_phone_infer(settings.VIDEO_PHONE_MODEL_PATH)
    return check_still(frame, detections, infer, max_cars=max_cars), infer is not None


def _video_phone_checker(keep_s: float = 0.6):
    """Verificador de celular ao volante do vídeo (desligado sem o modelo: VIDEO_PHONE_MODEL_PATH).
    ``keep_s``: o carro só é atualizado nos quadros analisados; precisa durar até o próximo."""
    from infrastructure.detectors.phone_video import VideoPhoneChecker, VideoPhoneParams, yolo_phone_infer
    infer = yolo_phone_infer(settings.VIDEO_PHONE_MODEL_PATH) if settings.VIDEO_PHONE else None
    return VideoPhoneChecker(infer, VideoPhoneParams(keep_s=keep_s))


def _process_video(filepath: str, camera_id: str, frame_skip: int = 1):
    global _video_processing_state
    
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        with _video_state_lock:
            _video_processing_state["error"] = "Não foi possível abrir o vídeo"
            _video_processing_state["running"] = False
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    
    detector = _get_coco_detector()
    if detector is None:
        with _video_state_lock:
            _video_processing_state["error"] = "Detector não disponível"
            _video_processing_state["running"] = False
        cap.release()
        return
    
    with _video_state_lock:
        _video_processing_state["total_frames"] = total_frames
        _video_processing_state["processed_frames"] = 0
        _video_processing_state["detections_count"] = 0
    
    phone = _video_phone_checker(max(0.6, 1.5 * max(1, frame_skip) / (fps if 1 <= fps <= 120 else 30.0)))
    phone_warned = False
    frame_idx = 0
    saved_count = 0
    recent: list = []          # infrações já gravadas: [categoria, bbox, instante no vídeo]
    warned: set = set()
    
    while True:
        with _video_state_lock:
            if not _video_processing_state["running"]:
                break
        
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0
        t_now = pos_ms / 1000.0 if pos_ms > 0 else frame_idx / (fps if 1 <= fps <= 120 else 30.0)

        # Celular ao volante: no quadro ORIGINAL (antes de reduzir) e fora do frame_skip enquanto há
        # carro grande; o quadro em que a suspeita se confirma é analisado e gravado normalmente
        phone_dets = phone.check(frame, t_now) if phone.hot(t_now) else []

        # Pula frames conforme frame_skip; o quadro extra do celular grava SÓ a suspeita
        skipped = frame_skip > 1 and frame_idx % frame_skip != 0
        if skipped and not phone_dets:
            continue
        
        # Redimensiona se necessário (1920 como na imagem: capacete e cinto precisam de resolução)
        h, w = frame.shape[:2]
        if w > 1920:
            scale = 1920 / w
            frame = cv2.resize(frame, (1920, int(h * scale)))
            h, w = frame.shape[:2]
        
        # Inferência: objetos + especialistas (capacete, cinto) + regras de imagem parada (moto com 3+).
        # Antes só rodava o COCO: vídeo enviado nunca gerava infração, e o mapa do campus ficava zerado.
        if skipped:
            found = list(phone_dets)
        else:
            try:
                found = detector.detect(frame)
            except Exception as e:
                logger.error(f"[UPLOAD VIDEO] Erro na inferência frame {frame_idx}: {e}")
                found = []
                if not phone_dets:
                    continue
            if phone.enabled:
                phone.set_cars(found, t_now)
            found = found + phone_dets
        if not skipped and any(d.get("category") in ("vehicle", "motorcycle", "person") for d in found):   # quadro vazio: pula
            try:
                spec, models = analyze_image(frame, found, video=True)
                found = found + spec
                from domain.zone_rules import still_image_rules
                found = found + still_image_rules(found)
                for name, on in models.items():
                    if not on and name not in warned:
                        warned.add(name)
                        logger.warning(f"[UPLOAD VIDEO] Modelo '{name}' indisponível: o vídeo não terá essa infração.")
                models = {**models, "phone_video": phone.enabled}
                if not phone.enabled and not phone_warned and settings.VIDEO_PHONE:
                    phone_warned = True
                    logger.warning("[UPLOAD VIDEO] Modelo de celular ausente: o vídeo não terá suspeita de celular ao volante.")
                with _video_state_lock:
                    _video_processing_state["models"] = models
            except Exception as e:
                if "erro" not in warned:
                    warned.add("erro")
                    logger.warning(f"[UPLOAD VIDEO] Especialistas falharam (frame {frame_idx}); seguindo só com objetos: {e}")
        # Banco: objetos como antes (por quadro); "com capacete/com cinto" não entram (não são objetos);
        # cada infração entra uma vez por ocorrência, não uma vez por quadro em que aparece
        detections = []
        for d in found:
            cat = d.get("category") or ""
            if cat == "animal" or (_is_specialist(d.get("source_model")) and not cat.endswith("_violation")):
                continue
            if cat.endswith("_violation"):
                box = d.get("bbox") or []
                car = _enclosing_vehicle(box, found) if cat == "seatbelt_violation" else None   # cinto: o carro é estável
                if _repeat_violation(recent, cat, box, t_now, SEATBELT_REPEAT_S if car is not None else None, car):
                    continue
            detections.append(d)
        
        # Salva detecções no banco (batch a cada 10 frames ou no final)
        if detections:
            db = SessionLocal()
            try:
                frame_id = generate_frame_id()
                saved_path = save_frame(_draw_detections_on_frame(frame, found, COLOR_MAP), frame_id)
                save_original(frame, saved_path)
                
                for det in detections:
                    db.add(DetectionModel(
                        id=str(uuid.uuid4()),
                        label=det.get("label", "unknown"),
                        category=det.get("category"),
                        confidence=det.get("confidence", 0.0),
                        bbox=det.get("bbox", []),
                        camera_id=camera_id,
                        source_model=det.get("source_model") or "coco_upload_video",
                        frame_path=saved_path,
                    ))
                    saved_count += 1
                db.commit()
            except Exception as e:
                db.rollback()
                logger.error(f"[UPLOAD VIDEO] Erro ao salvar frame {frame_idx}: {e}")
            finally:
                db.close()
        
        with _video_state_lock:
            _video_processing_state["processed_frames"] += 1
            _video_processing_state["detections_count"] += len(detections)
            _video_processing_state["current_frame"] = frame_idx
    
    cap.release()
    
    with _video_state_lock:
        _video_processing_state["running"] = False
    
    logger.info(f"[UPLOAD] Processamento de vídeo concluído: {filepath} - {saved_count} detecções salvas")


@router.post("/video")
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    camera_id: str = Form(default="upload_video"),
    frame_skip: int = Form(default=5, ge=1, le=30),
    lat: Optional[float] = Form(default=None),
    lon: Optional[float] = Form(default=None),
    place: Optional[str] = Form(default=None),
    note: Optional[str] = Form(default=None),
    auto_location: bool = Form(default=False),
):
    """
    Inicia processamento assíncrono de um vídeo.
    
    - **file**: arquivo de vídeo (mp4, avi, mov, mkv)
    - **camera_id**: identificador da câmera/origem
    - **frame_skip**: processa 1 a cada N frames (padrão 5)
    - **lat/lon/place**: onde o vídeo foi gravado no Campus Muzambinho (celular); vai para o mapa
    - **auto_location**: sem lat/lon, descobre o local pelo GPS do vídeo ou pelo nome do arquivo
      ("eng_agronomica_03.mp4"); se não achar, o vídeo entra no mapa como "sem local" para marcar depois
    """
    camera_id = clean_text(camera_id, "camera_id", 100) or "upload_video"
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Formato não suportado. Use: {', '.join(allowed_extensions)}")
    
    if (lat is None) != (lon is None):
        raise HTTPException(status_code=400, detail="Informe latitude e longitude juntas.")
    if lat is not None:
        campus.check_point(lat, lon)
        camera_id = campus.check_camera_id(camera_id)
    place = clean_text(place, "place", 120) if place else None
    note = clean_text(note, "note", 300) if note else None
    with _video_state_lock:
        if _video_processing_state["running"]:
            raise HTTPException(status_code=409, detail="Já existe um processamento de vídeo em andamento")
        # reserva já aqui: gravar o arquivo e achar o local demoram, e outro envio passaria no teste acima
        token = uuid.uuid4().hex
        _video_processing_state.update(running=True, filename=file.filename, total_frames=0, processed_frames=0,
                                       current_frame=0, detections_count=0, error=None, reservation=token, models=None)
    try:
        return await _start_upload(request, file, camera_id, frame_skip, lat, lon, place, note, auto_location,
                                   file_ext, token)
    except BaseException:
        with _video_state_lock:
            # libera só a nossa reserva (um cancelamento pode ter liberado e outro envio reservado)
            if _video_processing_state.get("reservation") == token:
                _video_processing_state["running"] = False
                _video_processing_state["reservation"] = None
        raise


async def _start_upload(request, file, camera_id, frame_skip, lat, lon, place, note, auto_location, file_ext, token):

    # Salva arquivo temporário
    temp_filename = f"{uuid.uuid4()}{file_ext}"
    filepath = os.path.join(UPLOAD_DIR, temp_filename)
    
    # Grava em blocos, com teto de tamanho (não carrega o vídeo inteiro na memória)
    max_bytes = int(settings.UPLOAD_VIDEO_MAX_MB) * 1024 * 1024
    written = 0
    try:
        with open(filepath, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail=f"Vídeo maior que {settings.UPLOAD_VIDEO_MAX_MB} MB.")
                f.write(chunk)
    except BaseException:
        try:
            os.remove(filepath)
        except OSError:
            pass
        raise
    
    location, location_source = None, None
    if lat is None and auto_location:
        user = (current_user(request) or {}).get("username")
        shown = re.sub(r"[^\w .()\-]", "_", os.path.basename(file.filename or "video"))[:120]
        try:
            det = await anyio.to_thread.run_sync(campus.detect_location, filepath, file.filename or "video")
            secs = await anyio.to_thread.run_sync(campus.video_seconds, filepath)
            rec = {"file": shown, "seconds": secs, "at": datetime.utcnow().isoformat(timespec="seconds") + "Z"}
            if camera_id == "upload_video" or not camera_id:
                camera_id = det["camera_id"]
            camera_id = campus.check_camera_id(camera_id)
            location_source = det["source"]
            # câmera já com ponto (talvez corrigido à mão): só soma a gravação, não move nem troca a nota
            already = (campus.load_locations().get(camera_id) or {}).get("lat") is not None
            if already:
                location_source = "existente"
            if det["lat"] is not None and not already:
                how = "GPS do vídeo" if det["source"] == "gps" else "nome do arquivo"
                location = await anyio.to_thread.run_sync(lambda: campus.set_location(
                    camera_id, det["lat"], det["lon"], det["place"], f"Local detectado pelo {how}", user,
                    keep_note=True, recording=rec))
            else:
                location = await anyio.to_thread.run_sync(lambda: campus.add_pending(camera_id, user, rec))
        except BaseException:
            try:
                os.remove(filepath)
            except OSError:
                pass
            raise
    elif lat is not None:
        # cv2 e disco fora do event loop: um arquivo malformado não congela o servidor
        user = (current_user(request) or {}).get("username")
        shown = re.sub(r"[^\w .()\-]", "_", os.path.basename(file.filename or "video"))[:120]
        try:
            secs = await anyio.to_thread.run_sync(campus.video_seconds, filepath)
            location = await anyio.to_thread.run_sync(lambda: campus.set_location(
                camera_id, lat, lon, place, note, user, keep_note=True,
                recording={"file": shown, "seconds": secs, "at": datetime.utcnow().isoformat(timespec="seconds") + "Z"}))
        except BaseException:
            try:
                os.remove(filepath)
            except OSError:
                pass
            raise

    # Inicia thread de processamento (se a reserva ainda é nossa: cancelado no meio, não começa)
    with _video_state_lock:
        if _video_processing_state.get("reservation") != token or not _video_processing_state["running"]:
            try:
                os.remove(filepath)
            except OSError:
                pass
            if _video_processing_state.get("reservation") == token:
                _video_processing_state["reservation"] = None
            raise HTTPException(status_code=409, detail="Envio cancelado antes de começar o processamento.")
        _video_processing_state["reservation"] = None
        _video_processing_state.update({
            "running": True,
            "filename": file.filename,
            "total_frames": 0,
            "processed_frames": 0,
            "current_frame": 0,
            "detections_count": 0,
            "error": None,
        })
    
    thread = threading.Thread(
        target=_process_video_background,
        args=(filepath, camera_id, frame_skip),
        daemon=True,
        name=f"upload-video-{uuid.uuid4().hex[:8]}",
    )
    
    with _video_state_lock:
        _video_processing_state["thread"] = thread
    
    thread.start()
    
    return {
        "status": "started",
        "filename": file.filename,
        "camera_id": camera_id,
        "frame_skip": frame_skip,
        "location": location,
        "location_source": location_source,
        "message": "Processamento iniciado em background. Use GET /api/upload/status para acompanhar."
    }


@router.get("/status")
def get_upload_status():
    """Retorna status do processamento de vídeo em andamento."""
    with _video_state_lock:
        state = _video_processing_state.copy()
    
    progress = 0
    if state["total_frames"] > 0:
        progress = round((state["processed_frames"] / state["total_frames"]) * 100, 1)
    
    return {
        "running": state["running"],
        "filename": state["filename"],
        "total_frames": state["total_frames"],
        "processed_frames": state["processed_frames"],
        "current_frame": state["current_frame"],
        "detections_count": state["detections_count"],
        "progress_percent": progress,
        "error": state["error"],
        "models": state.get("models"),        # especialistas que rodaram (capacete/cinto)
    }


@router.post("/video/cancel")
def cancel_video_processing(filename: Optional[str] = Query(default=None, max_length=300)):
    """Cancela o processamento de vídeo em andamento. Com `filename`, só cancela se for esse arquivo
    (a fila do mapa não pode parar o vídeo de outra pessoa)."""
    with _video_state_lock:
        if not _video_processing_state["running"]:
            return {"status": "not_running"}
        if filename is not None and _video_processing_state.get("filename") != filename:
            raise HTTPException(status_code=409, detail="O vídeo em processamento é outro.")
        _video_processing_state["running"] = False
    
    return {"status": "cancelled", "message": "Processamento cancelado"}