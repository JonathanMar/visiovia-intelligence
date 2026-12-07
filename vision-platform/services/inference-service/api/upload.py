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
import uuid
import logging
import threading
import time
from typing import Optional
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse

from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel
from infrastructure.storage.frame_storage import save_frame, generate_frame_id
from infrastructure.detectors.coco_detector import COCODetector
from infrastructure.detectors.pt_detector import PTDetector
from core.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/upload")

# Diretório para uploads
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "uploads")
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


def _get_coco_detector():
    """Carrega o COCODetector."""
    try:
        return COCODetector()
    except Exception as e:
        logger.warning(f"[UPLOAD] COCO Detector indisponível: {e}")
        return None


def _get_helmet_detector():
    """Carrega o detector de capacete (PTDetector)."""
    try:
        return PTDetector(
            model_path=settings.MODEL_PATH,
            input_width=settings.INPUT_WIDTH,
            input_height=settings.INPUT_HEIGHT,
            conf_threshold=settings.CONFIDENCE_THRESHOLD,
        )
    except Exception as e:
        logger.warning(f"[UPLOAD] Helmet Detector indisponível: {e}")
        return None


def _get_seatbelt_detector():
    """Carrega o detector de cinto de segurança (PTDetector)."""
    try:
        return PTDetector(
            model_path=settings.SEATBELT_MODEL_PATH,
            input_width=settings.SEATBELT_INPUT_WIDTH,
            input_height=settings.SEATBELT_INPUT_HEIGHT,
            conf_threshold=settings.CONFIDENCE_THRESHOLD,
        )
    except Exception as e:
        logger.warning(f"[UPLOAD] Seatbelt Detector indisponível: {e}")
        return None


def _crop_motorcycle_region(frame: np.ndarray, bbox: list, padding: float = 0.3) -> np.ndarray:
    """Recorta região da moto com padding para análise de capacete."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    
    x1_px = int(x1 * w)
    y1_px = int(y1 * h)
    x2_px = int(x2 * w)
    y2_px = int(y2 * h)
    
    box_w = x2_px - x1_px
    box_h = y2_px - y1_px
    pad_w = int(box_w * padding)
    pad_h = int(box_h * padding)
    
    x1_px = max(0, x1_px - pad_w)
    y1_px = max(0, y1_px - pad_h)
    x2_px = min(w, x2_px + pad_w)
    y2_px = min(h, y2_px + pad_h)
    
    crop = frame[y1_px:y2_px, x1_px:x2_px].copy()
    
    if crop.shape[0] < 64 or crop.shape[1] < 64:
        return frame.copy()
    
    return crop


def _postprocess_helmet(outputs: list, conf_threshold: float) -> list[dict]:
    """Processa saída do modelo de capacete (BikesHelmets/BikesNoHelmets)."""
    import numpy as np
    
    HELMET_CLASS_NAMES = {0: "BikesHelmets", 1: "BikesNoHelmets"}
    HELMET_CATEGORY_MAP = {
        "BikesHelmets": "motorcycle",
        "BikesNoHelmets": "helmet_violation",
    }
    
    if not outputs or outputs[0] is None:
        return []

    raw = outputs[0]
    if raw.ndim == 3:
        raw = raw[0]
    raw = raw.T

    detections = []
    for row in raw:
        bbox_raw = row[:4]
        scores = row[4:]

        confidence = float(np.max(scores))
        class_id = int(np.argmax(scores))

        if confidence < conf_threshold:
            continue

        label = HELMET_CLASS_NAMES.get(class_id, str(class_id))
        category = HELMET_CATEGORY_MAP.get(label, "other")

        cx, cy, w, h = bbox_raw
        x1 = max(0.0, min(1.0, float(cx - w / 2)))
        y1 = max(0.0, min(1.0, float(cy - h / 2)))
        x2 = max(0.0, min(1.0, float(cx + w / 2)))
        y2 = max(0.0, min(1.0, float(cy + h / 2)))

        detections.append({
            "label": label,
            "category": category,
            "confidence": round(confidence, 4),
            "bbox": [x1, y1, x2, y2],
            "is_motorcycle": True,
        })

    return detections


def _draw_detections_on_frame(frame: np.ndarray, detections: list[dict], color_map: dict) -> np.ndarray:
    """Desenha bounding boxes no frame."""
    h, w = frame.shape[:2]
    annotated = frame.copy()
    
    for det in detections:
        label = det.get("label", "?")
        category = det.get("category", "other")
        conf = det.get("confidence", 0.0)
        bbox = det.get("bbox", [0, 0, 1, 1])
        
        x1 = int(bbox[0] * w)
        y1 = int(bbox[1] * h)
        x2 = int(bbox[2] * w)
        y2 = int(bbox[3] * h)
        
        color = color_map.get(category, (0, 255, 0))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return annotated


@router.post("/image")
async def upload_image(
    file: UploadFile = File(...),
    camera_id: str = Form(default="upload_image"),
    save_frames: bool = Form(default=True),
):
    """
    Processa uma imagem e retorna as detecções (apenas COCO).
    
    - **file**: arquivo de imagem (jpg, png, etc.)
    - **camera_id**: identificador da câmera/origem
    - **save_frames**: se deve salvar frames anotados no banco
    """
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Formato não suportado. Use: {', '.join(allowed_extensions)}")
    
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if frame is None:
        raise HTTPException(status_code=400, detail="Não foi possível decodificar a imagem")
    
    h, w = frame.shape[:2]
    if w > 1920:
        scale = 1920 / w
        new_w = 1920
        new_h = int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))
        h, w = frame.shape[:2]
    
    detector = _get_coco_detector()
    if detector is None:
        raise HTTPException(status_code=503, detail="Detector não disponível")
    
    try:
        detections = detector.detect(frame)
    except Exception as e:
        logger.error(f"[UPLOAD] Erro na inferência: {e}")
        raise HTTPException(status_code=500, detail=f"Erro no processamento: {e}")
    
    # Anota frame
    color_map = {
        "vehicle": (255, 140, 0),
        "motorcycle": (0, 165, 255),
        "person": (0, 200, 80),
        "speed_violation": (0, 0, 255),
        "helmet_violation": (0, 0, 230),
        "seatbelt_violation": (0, 0, 200),
        "seatbelt_ok": (0, 200, 0),
    }
    annotated = _draw_detections_on_frame(frame, detections, color_map)
    
    frame_id = generate_frame_id()
    saved_path = save_frame(annotated, frame_id) if save_frames else None
    
    db = SessionLocal()
    saved_count = 0
    try:
        for det in detections:
            db.add(DetectionModel(
                id=str(uuid.uuid4()),
                label=det.get("label", "unknown"),
                category=det.get("category"),
                confidence=det.get("confidence", 0.0),
                bbox=det.get("bbox", []),
                camera_id=camera_id,
                source_model="coco_upload",
                frame_path=saved_path,
            ))
            saved_count += 1
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"[UPLOAD] Erro ao salvar no DB: {e}")
    finally:
        db.close()
    
    _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    import base64
    preview_b64 = base64.b64encode(buf).decode("ascii")
    
    return {
        "status": "success",
        "filename": file.filename,
        "camera_id": camera_id,
        "resolution": f"{w}x{h}",
        "detections_count": len(detections),
        "saved_count": saved_count,
        "preview": f"data:image/jpeg;base64,{preview_b64}",
        "detections": [
            {
                "label": d.get("label"),
                "category": d.get("category"),
                "confidence": round(d.get("confidence", 0) * 100, 1),
                "bbox": d.get("bbox"),
            }
            for d in detections
        ],
    }


@router.post("/image/full")
async def upload_image_full_pipeline(
    file: UploadFile = File(...),
    camera_id: str = Form(default="upload_image_full"),
    save_frames: bool = Form(default=True),
):
    """
    Processa uma imagem com pipeline COMPLETO:
    1. COCODetector detecta objetos (motos, veículos, pessoas)
    2. Para cada moto → recorta região → HelmetDetector classifica (capacete/sem)
    3. Para cada veículo → SeatbeltDetector classifica (cinto/sem)
    
    - **file**: arquivo de imagem (jpg, png, etc.)
    - **camera_id**: identificador da câmera/origem
    - **save_frames**: se deve salvar frames anotados no banco
    """
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Formato não suportado. Use: {', '.join(allowed_extensions)}")
    
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if frame is None:
        raise HTTPException(status_code=400, detail="Não foi possível decodificar a imagem")
    
    h, w = frame.shape[:2]
    if w > 1920:
        scale = 1920 / w
        new_w = 1920
        new_h = int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))
        h, w = frame.shape[:2]
    
    all_detections = []
    annotated = frame.copy()
    
    # 1. COCO Detection
    coco_detector = _get_coco_detector()
    if coco_detector is None:
        raise HTTPException(status_code=503, detail="COCO Detector não disponível")
    
    try:
        coco_detections = coco_detector.detect(frame)
    except Exception as e:
        logger.error(f"[UPLOAD FULL] Erro COCO: {e}")
        raise HTTPException(status_code=500, detail=f"Erro COCO: {e}")
    
    all_detections.extend(coco_detections)
    
    # Colors for drawing
    color_map = {
        "vehicle": (255, 140, 0),
        "motorcycle": (0, 165, 255),
        "person": (0, 200, 80),
        "speed_violation": (0, 0, 255),
        "helmet_violation": (0, 0, 230),
        "seatbelt_violation": (0, 0, 200),
        "seatbelt_ok": (0, 200, 0),
    }
    
    # 2. Helmet detection for motorcycles
    helmet_detector = _get_helmet_detector()
    motorcycle_detections = [d for d in coco_detections if d.get("is_motorcycle")]
    
    for moto_det in motorcycle_detections:
        if helmet_detector and helmet_detector.model is not None:
            crop = _crop_motorcycle_region(frame, moto_det["bbox"])
            try:
                helmet_outputs = helmet_detector.predict(crop)
                helmet_dets = _postprocess_helmet(helmet_outputs, settings.CONFIDENCE_THRESHOLD)
                
                # Mapear coordenadas do crop para frame original (aproximado)
                # Como o crop tem padding, a detecção de capacete será relativa ao crop
                # Para simplicidade, usamos bbox da moto original para helmet
                for h_det in helmet_dets:
                    # Usa bbox da moto como referência
                    h_det["bbox"] = moto_det["bbox"]
                    all_detections.append(h_det)
            except Exception as e:
                logger.error(f"[UPLOAD FULL] Erro Helmet: {e}")
    
    # 3. Seatbelt detection for vehicles
    seatbelt_detector = _get_seatbelt_detector()
    vehicle_detections = [d for d in coco_detections if d.get("category") == "vehicle"]
    
    for veh_det in vehicle_detections:
        if seatbelt_detector and seatbelt_detector.model is not None:
            # Para cinto, usa frame completo (modelo detecta pessoas dentro do veículo)
            try:
                sb_outputs = seatbelt_detector.predict(frame)
                # Postprocess seatbelt (simplificado)
                import numpy as np
                SEATBELT_CLASS_NAMES = {0: "person_without_seatbelt", 1: "person_with_seatbelt"}
                SEATBELT_CATEGORY_MAP = {
                    "person_with_seatbelt": "seatbelt_ok",
                    "person_without_seatbelt": "seatbelt_violation",
                }
                
                if sb_outputs and sb_outputs[0] is not None:
                    raw = sb_outputs[0]
                    if raw.ndim == 3:
                        raw = raw[0]
                    raw = raw.T
                    
                    for row in raw:
                        bbox_raw = row[:4]
                        scores = row[4:]
                        confidence = float(np.max(scores))
                        class_id = int(np.argmax(scores))
                        
                        if confidence < settings.CONFIDENCE_THRESHOLD:
                            continue
                        
                        label = SEATBELT_CLASS_NAMES.get(class_id, str(class_id))
                        category = SEATBELT_CATEGORY_MAP.get(label, "other")
                        
                        cx, cy, w_box, h_box = bbox_raw
                        x1 = max(0.0, min(1.0, float(cx - w_box / 2)))
                        y1 = max(0.0, min(1.0, float(cy - h_box / 2)))
                        x2 = max(0.0, min(1.0, float(cx + w_box / 2)))
                        y2 = max(0.0, min(1.0, float(cy + h_box / 2)))
                        
                        all_detections.append({
                            "label": label,
                            "category": category,
                            "confidence": round(confidence, 4),
                            "bbox": [x1, y1, x2, y2],
                            "is_motorcycle": False,
                        })
            except Exception as e:
                logger.error(f"[UPLOAD FULL] Erro Seatbelt: {e}")
    
    # Anota frame final
    annotated = _draw_detections_on_frame(frame, all_detections, color_map)
    
    frame_id = generate_frame_id()
    saved_path = save_frame(annotated, frame_id) if save_frames else None
    
    db = SessionLocal()
    saved_count = 0
    try:
        for det in all_detections:
            db.add(DetectionModel(
                id=str(uuid.uuid4()),
                label=det.get("label", "unknown"),
                category=det.get("category"),
                confidence=det.get("confidence", 0.0),
                bbox=det.get("bbox", []),
                camera_id=camera_id,
                source_model="full_pipeline_upload",
                frame_path=saved_path,
            ))
            saved_count += 1
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"[UPLOAD FULL] Erro ao salvar no DB: {e}")
    finally:
        db.close()
    
    _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    import base64
    preview_b64 = base64.b64encode(buf).decode("ascii")
    
    return {
        "status": "success",
        "filename": file.filename,
        "camera_id": camera_id,
        "resolution": f"{w}x{h}",
        "detections_count": len(all_detections),
        "saved_count": saved_count,
        "preview": f"data:image/jpeg;base64,{preview_b64}",
        "detections": [
            {
                "label": d.get("label"),
                "category": d.get("category"),
                "confidence": round(d.get("confidence", 0) * 100, 1),
                "bbox": d.get("bbox"),
            }
            for d in all_detections
        ],
    }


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
    
    frame_idx = 0
    saved_count = 0
    
    while True:
        with _video_state_lock:
            if not _video_processing_state["running"]:
                break
        
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        
        # Pula frames conforme frame_skip
        if frame_skip > 1 and frame_idx % frame_skip != 0:
            continue
        
        # Redimensiona se necessário
        h, w = frame.shape[:2]
        if w > 1280:
            scale = 1280 / w
            frame = cv2.resize(frame, (1280, int(h * scale)))
            h, w = frame.shape[:2]
        
        # Inferência
        try:
            detections = detector.detect(frame)
        except Exception as e:
            logger.error(f"[UPLOAD VIDEO] Erro na inferência frame {frame_idx}: {e}")
            continue
        
        # Salva detecções no banco (batch a cada 10 frames ou no final)
        if detections:
            db = SessionLocal()
            try:
                frame_id = generate_frame_id()
                saved_path = save_frame(frame, frame_id)
                
                for det in detections:
                    db.add(DetectionModel(
                        id=str(uuid.uuid4()),
                        label=det.get("label", "unknown"),
                        category=det.get("category"),
                        confidence=det.get("confidence", 0.0),
                        bbox=det.get("bbox", []),
                        camera_id=camera_id,
                        source_model="coco_upload_video",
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
    file: UploadFile = File(...),
    camera_id: str = Form(default="upload_video"),
    frame_skip: int = Form(default=5, ge=1, le=30),
):
    """
    Inicia processamento assíncrono de um vídeo.
    
    - **file**: arquivo de vídeo (mp4, avi, mov, mkv)
    - **camera_id**: identificador da câmera/origem
    - **frame_skip**: processa 1 a cada N frames (padrão 5)
    """
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Formato não suportado. Use: {', '.join(allowed_extensions)}")
    
    with _video_state_lock:
        if _video_processing_state["running"]:
            raise HTTPException(status_code=409, detail="Já existe um processamento de vídeo em andamento")
    
    # Salva arquivo temporário
    temp_filename = f"{uuid.uuid4()}{file_ext}"
    filepath = os.path.join(UPLOAD_DIR, temp_filename)
    
    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)
    
    # Inicia thread de processamento
    with _video_state_lock:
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
    }


@router.post("/video/cancel")
def cancel_video_processing():
    """Cancela o processamento de vídeo em andamento."""
    with _video_state_lock:
        if not _video_processing_state["running"]:
            return {"status": "not_running"}
        _video_processing_state["running"] = False
    
    return {"status": "cancelled", "message": "Processamento cancelado"}