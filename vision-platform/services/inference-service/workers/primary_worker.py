import time
import logging
import cv2
import numpy as np

from infrastructure.detectors.coco_detector import COCODetector
from infrastructure.storage.frame_storage import generate_frame_id
from core.settings import settings

logger = logging.getLogger(__name__)


def _crop_motorcycle_region(frame: np.ndarray, bbox: list, padding: float = 0.3) -> np.ndarray:
    """Recorta região da moto com padding para análise de capacete."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    
    # Converte bbox normalizado para pixels
    x1_px = int(x1 * w)
    y1_px = int(y1 * h)
    x2_px = int(x2 * w)
    y2_px = int(y2 * h)
    
    # Adiciona padding
    box_w = x2_px - x1_px
    box_h = y2_px - y1_px
    pad_w = int(box_w * padding)
    pad_h = int(box_h * padding)
    
    x1_px = max(0, x1_px - pad_w)
    y1_px = max(0, y1_px - pad_h)
    x2_px = min(w, x2_px + pad_w)
    y2_px = min(h, y2_px + pad_h)
    
    # Recorta
    crop = frame[y1_px:y2_px, x1_px:x2_px].copy()
    
    # Se crop muito pequeno, retorna frame original
    if crop.shape[0] < 64 or crop.shape[1] < 64:
        return frame.copy()
    
    return crop


def primary_worker(frame_queue, moto_queue, detection_queue, vehicle_queue=None):
    """
    Worker principal — Etapa 1 do pipeline multi-model.

    1. Captura frames da frame_queue
    2. Aplica FRAME_SKIP para controle de FPS de inferência
    3. Executa YOLOv8n COCO para detectar veículos, pessoas e motos
    4. Se moto detectada → recorta região e envia para moto_queue (helmet_worker)
    5. Se veículo detectado → envia frame para vehicle_queue (seatbelt_worker)
    6. Sempre envia detecções COCO para detection_queue (persistência)
    """
    detector = COCODetector()
    frame_count = 0

    logger.info("[PRIMARY] Worker iniciado com modelo COCO.")

    while True:
        try:
            frame = frame_queue.get()
            frame_count += 1

            # Aplica frame skip para reduzir carga de inferência
            if frame_count % settings.FRAME_SKIP != 0:
                continue

            frame_id = generate_frame_id()
            start = time.time()
            detections = detector.detect(frame)
            latency_ms = round((time.time() - start) * 1000, 2)

            has_motorcycle = any(d["is_motorcycle"] for d in detections)
            has_vehicle = any(
                d.get("category") == "vehicle" for d in detections
            )

            # Payload para persistência (sempre enviado)
            payload = {
                "frame_id":   frame_id,
                "frame":      frame,      # frame salvo pelo persistence_worker
                "detections": detections,
                "count":      len(detections),
                "latency_ms": latency_ms,
                "timestamp":  time.time(),
                "camera_id":  settings.CAMERA_ID,
                "source_model": "coco",
            }

            # Envia para persistência (descarta mais antigo se cheio)
            if detection_queue.full():
                try:
                    detection_queue.get_nowait()
                except Exception:
                    pass
            detection_queue.put_nowait(payload)

            # Se há moto → recorta região da moto e envia para análise de capacete
            if has_motorcycle:
                # Pega a primeira moto detectada
                motorcycle_det = next(d for d in detections if d["is_motorcycle"])
                motorcycle_crop = _crop_motorcycle_region(frame, motorcycle_det["bbox"])
                
                moto_payload = {
                    "frame_id":  frame_id,
                    "frame":     motorcycle_crop,  # crop da região da moto
                    "timestamp": time.time(),
                    "camera_id": settings.CAMERA_ID,
                    "motorcycle_bbox": motorcycle_det["bbox"],  # bbox original para referência
                }
                if moto_queue.full():
                    try:
                        moto_queue.get_nowait()
                    except Exception:
                        pass
                moto_queue.put_nowait(moto_payload)

            # Se há veículo → envia para análise de cinto de segurança
            if has_vehicle and vehicle_queue is not None:
                seatbelt_payload = {
                    "frame_id":  frame_id,
                    "frame":     frame,
                    "timestamp": time.time(),
                    "camera_id": settings.CAMERA_ID,
                }
                if vehicle_queue.full():
                    try:
                        vehicle_queue.get_nowait()
                    except Exception:
                        pass
                vehicle_queue.put_nowait(seatbelt_payload)

            del frame

        except Exception as e:
            logger.error("[PRIMARY] Erro: %s", e)
            time.sleep(1)

