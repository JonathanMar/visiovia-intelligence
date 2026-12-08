import time
import logging
import cv2
import numpy as np

from infrastructure.detectors.coco_detector import COCODetector
from infrastructure.detectors.road_detector import RoadDetector
from infrastructure.storage.frame_storage import generate_frame_id
from core.settings import settings

logger = logging.getLogger(__name__)


def _crop_region_with_metadata(
    frame: np.ndarray, bbox: list, padding: float
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int]]:
    """Recorta região com padding e retorna (crop, crop_bbox_px, orig_shape)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    x1_px = int(x1 * w)
    y1_px = int(y1 * h)
    x2_px = int(x2 * w)
    y2_px = int(y2 * h)

    box_w = max(0, x2_px - x1_px)
    box_h = max(0, y2_px - y1_px)
    pad_w = int(box_w * padding)
    pad_h = int(box_h * padding)

    x1_px = max(0, min(w, x1_px - pad_w))
    y1_px = max(0, min(h, y1_px - pad_h))
    x2_px = max(0, min(w, x2_px + pad_w))
    y2_px = max(0, min(h, y2_px + pad_h))

    if x2_px <= x1_px or y2_px <= y1_px:
        return frame.copy(), (0, 0, w, h), (h, w)

    crop = frame[y1_px:y2_px, x1_px:x2_px].copy()

    if crop.shape[0] < 64 or crop.shape[1] < 64:
        return frame.copy(), (0, 0, w, h), (h, w)

    return crop, (x1_px, y1_px, x2_px, y2_px), (h, w)


def _crop_motorcycle_region(frame: np.ndarray, bbox: list, padding: float = 0.3) -> np.ndarray:
    """Recorta região da moto com padding para análise de capacete."""
    crop, _, _ = _crop_region_with_metadata(frame, bbox, padding)
    return crop


def _crop_vehicle_region(frame: np.ndarray, bbox: list, padding: float = 0.2) -> np.ndarray:
    """Recorta região do veículo com padding para análise de cinto."""
    return _crop_motorcycle_region(frame, bbox, padding)


def _crop_vehicle_region_with_metadata(
    frame: np.ndarray, bbox: list, padding: float = 0.2
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int]]:
    """Recorta região do veículo com padding e retorna metadados reais do recorte."""
    return _crop_region_with_metadata(frame, bbox, padding)


def _is_in_counting_roi(bbox: list, counting_roi: list) -> bool:
    """Verifica se bbox intersecta a ROI da linha de contagem."""
    bx1, by1, bx2, by2 = bbox
    rx1, ry1, rx2, ry2 = counting_roi

    # Centro do bbox
    cx = (bx1 + bx2) / 2
    cy = (by1 + by2) / 2

    return rx1 <= cx <= rx2 and ry1 <= cy <= ry2


def _adjust_bbox_to_original(
    crop_bbox: list,
    crop_origin: tuple,
    orig_shape: tuple,
    crop_shape: tuple | None = None,
) -> list:
    """
    Converte bbox do crop (normalizado 0-1) para coordenadas do frame original.
    crop_origin: (x_offset, y_offset) em pixels do crop no frame original
    orig_shape: (height, width) do frame original
    crop_shape: (height, width) em pixels do crop real
    """
    cx1, cy1, cx2, cy2 = crop_bbox
    ox, oy = crop_origin
    oh, ow = orig_shape
    ch, cw = crop_shape if crop_shape is not None else orig_shape

    if oh <= 0 or ow <= 0 or ch <= 0 or cw <= 0:
        return [0.0, 0.0, 0.0, 0.0]

    bx1 = (ox + cx1 * cw) / ow
    by1 = (oy + cy1 * ch) / oh
    bx2 = (ox + cx2 * cw) / ow
    by2 = (oy + cy2 * ch) / oh

    return [
        max(0.0, min(1.0, float(bx1))),
        max(0.0, min(1.0, float(by1))),
        max(0.0, min(1.0, float(bx2))),
        max(0.0, min(1.0, float(by2))),
    ]


def _prepare_road_crop(
    road_detector: RoadDetector,
    frame: np.ndarray,
    road_bbox: list,
    padding: float = 0.05,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """
    Executa `road_detector.crop_to_road()` e retorna `(road_crop, (ox, oy), (ch, cw))`
    alinhado exatamente aos deslocamentos e dimensões do recorte produzido.
    """
    orig_h, orig_w = frame.shape[:2]
    road_crop = road_detector.crop_to_road(frame, road_bbox, padding=padding)
    crop_h, crop_w = road_crop.shape[:2]

    if crop_h == orig_h and crop_w == orig_w:
        return road_crop, (0, 0), (crop_h, crop_w)

    rx1, ry1, _, _ = road_bbox
    crop_origin_x = max(0, min(orig_w, int(rx1 * orig_w) - int(orig_w * padding)))
    crop_origin_y = max(0, min(orig_h, int(ry1 * orig_h) - int(orig_h * padding)))
    return road_crop, (crop_origin_x, crop_origin_y), (crop_h, crop_w)


def primary_worker(frame_queue, moto_queue, detection_queue, vehicle_queue=None):
    """
    Worker principal — Pipeline otimizado com detecção de pista primeiro.

    Pipeline:
    1. Detecta região da pista (segmentação)
    2. Recorta frame para região da pista (reduz área de busca)
    3. Detecta veículos na pista com YOLOv8n COCO
    4. Prioriza processamento próximo à linha de contagem (ROI)
    5. Cascata: Moto → capacete, Carro/Ônibus/Caminhão → cinto
    """
    road_detector = RoadDetector()
    vehicle_detector = COCODetector()
    frame_count = 0

    logger.info("[PRIMARY] Worker iniciado: Road Detection → Vehicle Detection → Cascade")

    while True:
        try:
            frame = frame_queue.get()
            frame_count += 1

            # Aplica frame skip para reduzir carga de inferência
            if frame_count % settings.FRAME_SKIP != 0:
                continue

            frame_id = generate_frame_id()
            orig_h, orig_w = frame.shape[:2]

            # ============================================================
            # ETAPA 1: Detecção de Pista (Road Detection)
            # ============================================================
            road_start = time.time()
            road_result = road_detector.detect(
                frame,
                counting_line_y=settings.COUNTING_LINE_Y
            )
            road_latency = round((time.time() - road_start) * 1000, 2)

            road_bbox = road_result["road_bbox"]
            counting_roi = road_result["counting_line_roi"]
            road_mask = road_result["road_mask"]

            logger.debug(f"[PRIMARY] Road bbox: {road_bbox}, Counting ROI: {counting_roi}, latency: {road_latency}ms")

            # ============================================================
            # ETAPA 2: Recorta para região da pista
            # ============================================================
            road_crop, (crop_origin_x, crop_origin_y), (crop_h, crop_w) = _prepare_road_crop(
                road_detector, frame, road_bbox, padding=0.05
            )

            # ============================================================
            # ETAPA 3: Detecção de veículos na pista
            # ============================================================
            vehicle_start = time.time()
            detections = [d for d in vehicle_detector.detect(road_crop) if d.get("category") != "animal"]
            vehicle_latency = round((time.time() - vehicle_start) * 1000, 2)

            # Ajusta bboxes das detecções para frame original
            adjusted_detections = []
            for det in detections:
                orig_bbox = _adjust_bbox_to_original(
                    det["bbox"],
                    (crop_origin_x, crop_origin_y),
                    (orig_h, orig_w),
                    crop_shape=(crop_h, crop_w),
                )
                det["bbox"] = orig_bbox
                adjusted_detections.append(det)

            # ============================================================
            # ETAPA 4: Prioriza detecções na ROI da linha de contagem
            # ============================================================
            priority_detections = []
            normal_detections = []

            for det in adjusted_detections:
                if _is_in_counting_roi(det["bbox"], counting_roi):
                    det["priority"] = "high"
                    priority_detections.append(det)
                else:
                    det["priority"] = "normal"
                    normal_detections.append(det)

            # Log de estatísticas
            total_det = len(adjusted_detections)
            priority_count = len(priority_detections)
            logger.debug(f"[PRIMARY] Total: {total_det}, Priority (counting line): {priority_count}")

            # ============================================================
            # ETAPA 5: Cascata de detecções especializadas
            # ============================================================
            has_motorcycle = any(d.get("is_motorcycle") for d in adjusted_detections)
            has_vehicle = any(
                d.get("category") == "vehicle" for d in adjusted_detections
            )

            # Prepara payload para persistência
            total_latency = road_latency + vehicle_latency
            payload = {
                "frame_id":    frame_id,
                "frame":       frame,
                "detections":  adjusted_detections,
                "count":       total_det,
                "latency_ms":  total_latency,
                "timestamp":   time.time(),
                "camera_id":   settings.CAMERA_ID,
                "source_model": "coco",
                "road_bbox":   road_bbox,
                "counting_roi": counting_roi,
                "road_latency_ms": road_latency,
                "vehicle_latency_ms": vehicle_latency,
            }

            # Envia para persistência
            if detection_queue.full():
                try:
                    detection_queue.get_nowait()
                except Exception:
                    pass
            detection_queue.put_nowait(payload)

            # --- Cascata: Moto → Capacete ---
            if has_motorcycle:
                # Prioriza motos na ROI de contagem
                motorcycles = [d for d in adjusted_detections if d.get("is_motorcycle")]
                motorcycles.sort(key=lambda d: 0 if d.get("priority") == "high" else 1)

                for moto_det in motorcycles:
                    motorcycle_crop = _crop_motorcycle_region(frame, moto_det["bbox"])

                    moto_payload = {
                        "frame_id":       frame_id,
                        "frame":          motorcycle_crop,
                        "timestamp":      time.time(),
                        "camera_id":      settings.CAMERA_ID,
                        "motorcycle_bbox": moto_det["bbox"],
                        "priority":       moto_det.get("priority", "normal"),
                    }
                    if moto_queue.full():
                        try:
                            moto_queue.get_nowait()
                        except Exception:
                            pass
                    moto_queue.put_nowait(moto_payload)

            # --- Cascata: Veículo (carro/ônibus/caminhão) → Cinto ---
            if has_vehicle and vehicle_queue is not None:
                vehicles = [d for d in adjusted_detections if d.get("category") == "vehicle"]
                vehicles.sort(key=lambda d: 0 if d.get("priority") == "high" else 1)

                for veh_det in vehicles:
                    vehicle_crop, crop_bbox, orig_shape = _crop_vehicle_region_with_metadata(
                        frame, veh_det["bbox"]
                    )

                    seatbelt_payload = {
                        "frame_id":     frame_id,
                        "frame":        vehicle_crop,
                        "timestamp":    time.time(),
                        "camera_id":    settings.CAMERA_ID,
                        "vehicle_bbox": veh_det["bbox"],
                        "crop_bbox":    crop_bbox,
                        "orig_shape":   orig_shape,
                        "vehicle_label": veh_det.get("label", "vehicle"),
                        "priority":     veh_det.get("priority", "normal"),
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