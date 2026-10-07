"""
Endpoints de upload de mídia (imagens e vídeos) para processamento offline.

Fluxo:
  POST /api/upload/image    → processa uma imagem e retorna detecções
  POST /api/upload/video    → processa um vídeo frame a frame
  GET  /api/upload/status   → status do processamento de vídeo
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


def _get_detector():
    """Carrega o COCODetector."""
    try:
        return COCODetector()
    except Exception as e:
        logger.warning(f"[UPLOAD] Detector indisponível: {e}")
        return None


@router.post("/image")
async def upload_image(
    file: UploadFile = File(...),
    camera_id: str = Form(default="upload_image"),
    save_frames: bool = Form(default=True),
):
    """
    Processa uma imagem e retorna as detecções.
    
    - **file**: arquivo de imagem (jpg, png, etc.)
    - **camera_id**: identificador da câmera/origem
    - **save_frames**: se deve salvar frames anotados no banco
    """
    # Valida tipo de arquivo
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Formato não suportado. Use: {', '.join(allowed_extensions)}")
    
    # Lê o arquivo
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if frame is None:
        raise HTTPException(status_code=400, detail="Não foi possível decodificar a imagem")
    
    # Redimensiona se muito grande (max 1920px width)
    h, w = frame.shape[:2]
    if w > 1920:
        scale = 1920 / w
        new_w = 1920
        new_h = int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))
        h, w = frame.shape[:2]
    
    # Inferência
    detector = _get_detector()
    if detector is None:
        raise HTTPException(status_code=503, detail="Detector não disponível")
    
    try:
        detections = detector.detect(frame)
    except Exception as e:
        logger.error(f"[UPLOAD] Erro na inferência: {e}")
        raise HTTPException(status_code=500, detail=f"Erro no processamento: {e}")
    
    # Anota frame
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
        
        color = (0, 255, 0) if category != "speed_violation" else (0, 0, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Salva frame anotado
    frame_id = generate_frame_id()
    saved_path = save_frame(annotated, frame_id) if save_frames else None
    
    # Salva detecções no banco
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
    
    # Codifica frame anotado em base64 para preview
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


def _process_video_background(filepath: str, camera_id: str, frame_skip: int = 1):
    """Thread background para processar vídeo."""
    global _video_processing_state
    
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        with _video_state_lock:
            _video_processing_state["error"] = "Não foi possível abrir o vídeo"
            _video_processing_state["running"] = False
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    
    detector = _get_detector()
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