import time
import logging

from infrastructure.detectors.coco_detector import COCODetector
from infrastructure.storage.frame_storage import generate_frame_id
from core.settings import settings

logger = logging.getLogger(__name__)


def primary_worker(frame_queue, moto_queue, detection_queue, vehicle_queue=None):
    """
    Worker principal — Etapa 1 do pipeline multi-model.

    1. Captura frames da frame_queue
    2. Aplica FRAME_SKIP para controle de FPS de inferência
    3. Executa YOLOv8n COCO para detectar veículos, pessoas e motos
    4. Se moto detectada → envia frame para moto_queue (helmet_worker)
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

            # Se há moto → envia para análise de capacete
            if has_motorcycle:
                moto_payload = {
                    "frame_id":  frame_id,   # mesmo frame_id (frame já será salvo)
                    "frame":     frame,
                    "timestamp": time.time(),
                    "camera_id": settings.CAMERA_ID,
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

