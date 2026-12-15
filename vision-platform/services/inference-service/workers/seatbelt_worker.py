import logging
import time
from typing import Any

import numpy as np

from core.settings import settings
from infrastructure.detectors.coco_detector import _nms
from infrastructure.detectors.onnx_detector import ONNXDetector

logger = logging.getLogger(__name__)

# Classes do modelo ONNX de cinto de segurança (shape de saída [1, 6, 8400])
SEATBELT_CLASS_NAMES: dict[int, str] = {
    0: "person_without_seatbelt",
    1: "person_with_seatbelt",
}

SEATBELT_CATEGORY_MAP: dict[str, str] = {
    "person_with_seatbelt": "seatbelt_ok",
    "person_without_seatbelt": "seatbelt_violation",
}

SEATBELT_NMS_IOU_THRESHOLD = 0.45


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def postprocess_seatbelt(
    outputs: list,
    conf_threshold: float,
    input_width: int = 640,
    input_height: int = 640,
    preprocess_meta: dict[str, Any] | None = None,
    iou_threshold: float = SEATBELT_NMS_IOU_THRESHOLD,
    class_names: dict[int, str] | None = None,
) -> list[dict]:
    """
    Converte saída ONNX `[1, 6, 8400]` do modelo de cinto de segurança em
    detecções normalizadas [0, 1] relativas ao recorte de entrada, aplicando NMS.

    Serve a qualquer YOLO de detecção no formato Ultralytics (`[1, 4 + nc, N]`): passe
    `class_names` com as `nc` classes do modelo (é assim que os modelos extras de
    `infrastructure/detectors/plugins.py` são decodificados).

    As coordenadas `cx, cy, w, h` do modelo ONNX estão em pixels do tensor de
    entrada (`input_width × input_height`, padrão 640×640). Quando `preprocess_meta`
    é fornecido, desfaz o padding/escala do letterbox antes da normalização.
    """
    if not outputs or outputs[0] is None:
        return []

    raw = np.asarray(outputs[0])
    names = class_names if class_names is not None else SEATBELT_CLASS_NAMES
    expected_channels = 4 + len(names)

    if raw.ndim == 3:
        if raw.shape[0] != 1 or raw.shape[1] != expected_channels or raw.shape[2] <= 0:
            raise ValueError(
                f"Layout de saída inválido para o modelo: esperado [1, {expected_channels}, N], "
                f"recebido {raw.shape}"
            )
        raw = raw[0]
    elif raw.ndim == 2:
        if raw.shape[0] != expected_channels or raw.shape[1] <= 0:
            raise ValueError(
                f"Layout de saída inválido para o modelo: esperado [{expected_channels}, N], "
                f"recebido {raw.shape}"
            )
    else:
        raise ValueError(
            f"Layout de saída inválido para o modelo: esperado [1, {expected_channels}, N] "
            f"ou [{expected_channels}, N], recebido {raw.shape}"
        )

    raw = raw.T  # [num_anchors, 6]

    scores = raw[:, 4:expected_channels]
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(scores.shape[0]), class_ids]
    keep_indices = np.where(confidences >= conf_threshold)[0]
    if keep_indices.size == 0:
        return []

    if preprocess_meta is not None:
        pad_x = float(preprocess_meta.get("pad_x", 0.0))
        pad_y = float(preprocess_meta.get("pad_y", 0.0))
        scale_x = float(preprocess_meta.get("scale_x", 1.0))
        scale_y = float(preprocess_meta.get("scale_y", 1.0))
        orig_w = float(preprocess_meta.get("orig_w", input_width))
        orig_h = float(preprocess_meta.get("orig_h", input_height))
    else:
        pad_x = 0.0
        pad_y = 0.0
        scale_x = 1.0
        scale_y = 1.0
        orig_w = float(input_width)
        orig_h = float(input_height)

    if scale_x <= 0.0 or scale_y <= 0.0 or orig_w <= 0.0 or orig_h <= 0.0:
        raise ValueError("Metadados geométricos inválidos para pós-processamento.")

    detections: list[dict] = []
    for idx in keep_indices:
        cx, cy, w_box, h_box = raw[idx, :4]

        x1_tensor = float(cx - w_box / 2.0)
        y1_tensor = float(cy - h_box / 2.0)
        x2_tensor = float(cx + w_box / 2.0)
        y2_tensor = float(cy + h_box / 2.0)

        x1 = _clamp01(((x1_tensor - pad_x) / scale_x) / orig_w)
        y1 = _clamp01(((y1_tensor - pad_y) / scale_y) / orig_h)
        x2 = _clamp01(((x2_tensor - pad_x) / scale_x) / orig_w)
        y2 = _clamp01(((y2_tensor - pad_y) / scale_y) / orig_h)

        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(class_ids[idx])
        confidence = float(confidences[idx])
        label = names.get(class_id, str(class_id))
        category = SEATBELT_CATEGORY_MAP.get(label, "other")

        detections.append({
            "class_id": class_id,
            "label": label,
            "category": category,
            "confidence": round(confidence, 4),
            "bbox": [x1, y1, x2, y2],
            "is_motorcycle": False,
        })

    return _nms(detections, iou_threshold)


def _validate_crop_metadata(
    crop_bbox: Any,
    orig_shape: Any,
    crop_frame_shape: tuple[int, ...] | None = None,
) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    """Valida que `crop_bbox` e `orig_shape` existem e representam um recorte válido."""
    if not isinstance(crop_bbox, (list, tuple)) or len(crop_bbox) != 4:
        raise ValueError(f"Metadado 'crop_bbox' ausente ou inválido: {crop_bbox!r}")
    if not isinstance(orig_shape, (list, tuple)) or len(orig_shape) != 2:
        raise ValueError(f"Metadado 'orig_shape' ausente ou inválido: {orig_shape!r}")

    try:
        crop_x1, crop_y1, crop_x2, crop_y2 = (int(v) for v in crop_bbox)
        orig_h, orig_w = (int(v) for v in orig_shape)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"Metadados de recorte não numéricos (crop_bbox={crop_bbox!r}, orig_shape={orig_shape!r})"
        ) from e

    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"'orig_shape' inválido: {(orig_h, orig_w)}")

    if (
        crop_x1 < 0
        or crop_y1 < 0
        or crop_x2 > orig_w
        or crop_y2 > orig_h
        or crop_x2 <= crop_x1
        or crop_y2 <= crop_y1
    ):
        raise ValueError(
            f"'crop_bbox' fora dos limites do frame {orig_w}x{orig_h}: "
            f"{(crop_x1, crop_y1, crop_x2, crop_y2)}"
        )

    if crop_frame_shape is not None:
        expected_h = crop_y2 - crop_y1
        expected_w = crop_x2 - crop_x1
        if len(crop_frame_shape) < 2 or crop_frame_shape[:2] != (expected_h, expected_w):
            raise ValueError(
                f"Dimensões do recorte {crop_frame_shape[:2]} divergem de "
                f"'crop_bbox' {(expected_h, expected_w)}"
            )

    return (crop_x1, crop_y1, crop_x2, crop_y2), (orig_h, orig_w)


def remap_crop_bbox_to_frame(
    crop_rel_bbox: list[float],
    crop_bbox: tuple[int, int, int, int] | list[int] | None,
    orig_shape: tuple[int, int] | list[int] | None,
) -> list[float]:
    """
    Remapeia bbox normalizado [0, 1] relativo ao recorte do veículo para
    coordenadas normalizadas [0, 1] no frame original completo.

    Exige `crop_bbox` e `orig_shape` válidos; não realiza fallback aproximado.
    """
    if not isinstance(crop_rel_bbox, (list, tuple)) or len(crop_rel_bbox) != 4:
        raise ValueError(f"'crop_rel_bbox' inválido: {crop_rel_bbox!r}")

    (crop_x1, crop_y1, crop_x2, crop_y2), (orig_h, orig_w) = _validate_crop_metadata(
        crop_bbox, orig_shape
    )
    cx1, cy1, cx2, cy2 = (float(v) for v in crop_rel_bbox)
    crop_w = crop_x2 - crop_x1
    crop_h = crop_y2 - crop_y1

    fx1 = (crop_x1 + cx1 * crop_w) / orig_w
    fy1 = (crop_y1 + cy1 * crop_h) / orig_h
    fx2 = (crop_x1 + cx2 * crop_w) / orig_w
    fy2 = (crop_y1 + cy2 * crop_h) / orig_h
    return [_clamp01(fx1), _clamp01(fy1), _clamp01(fx2), _clamp01(fy2)]


def process_seatbelt_item(
    detector: ONNXDetector,
    item: dict[str, Any],
    conf_threshold: float,
    iou_threshold: float = SEATBELT_NMS_IOU_THRESHOLD,
) -> tuple[list[dict], float]:
    """Executa inferência ONNX, pós-processamento e remapeamento de um item da fila."""
    frame: np.ndarray = item["frame"]
    crop_bbox = item.get("crop_bbox")
    orig_shape = item.get("orig_shape")

    validated_crop_bbox, validated_orig_shape = _validate_crop_metadata(
        crop_bbox=crop_bbox,
        orig_shape=orig_shape,
        crop_frame_shape=getattr(frame, "shape", None),
    )

    start = time.time()
    raw_outputs, meta = detector.predict_with_metadata(
        frame,
        letterbox=True,
        convert_bgr_to_rgb=True,
    )
    latency_ms = round((time.time() - start) * 1000, 2)

    detections = postprocess_seatbelt(
        raw_outputs,
        conf_threshold=conf_threshold,
        input_width=detector.input_width,
        input_height=detector.input_height,
        preprocess_meta=meta,
        iou_threshold=iou_threshold,
    )

    for det in detections:
        det["bbox"] = remap_crop_bbox_to_frame(
            det["bbox"],
            crop_bbox=validated_crop_bbox,
            orig_shape=validated_orig_shape,
        )

    return detections, latency_ms


def seatbelt_worker(vehicle_queue, detection_queue):
    """
    Worker de cinto de segurança — Etapa 3b do pipeline multi-model.

    Recebe recortes de veículos identificados pelo `primary_worker`, executa
    inferência ONNX Runtime real (`seatbelt.onnx`), remapeia as coordenadas para
    o frame original e envia resultados para `detection_queue` com
    `source_model='seatbelt'`.
    """
    try:
        detector = ONNXDetector(
            model_path=settings.SEATBELT_MODEL_PATH,
            input_width=settings.SEATBELT_INPUT_WIDTH,
            input_height=settings.SEATBELT_INPUT_HEIGHT,
            allow_mock=False,
        )
        detector.validate_output_contract(
            expected_channels=4 + len(SEATBELT_CLASS_NAMES),
            expected_ndim=3,
        )
    except Exception as e:
        logger.critical(
            "[SEATBELT] Falha crítica ao carregar modelo ONNX (%s). Worker encerrado.",
            e,
        )
        return

    logger.info(
        "[SEATBELT] Worker iniciado com modelo ONNX: %s (%dx%d).",
        settings.SEATBELT_MODEL_PATH,
        settings.SEATBELT_INPUT_WIDTH,
        settings.SEATBELT_INPUT_HEIGHT,
    )

    while True:
        try:
            item = vehicle_queue.get()

            frame: np.ndarray = item["frame"]
            frame_id: str = item["frame_id"]
            camera_id: str = item["camera_id"]
            timestamp: float = item["timestamp"]

            detections, latency_ms = process_seatbelt_item(
                detector=detector,
                item=item,
                conf_threshold=settings.CONFIDENCE_THRESHOLD,
            )

            if not detections:
                del frame
                continue

            # Envia para persistência SEM o frame (já salvo pelo primary)
            payload = {
                "frame_id": frame_id,
                "frame": None,
                "detections": detections,
                "count": len(detections),
                "latency_ms": latency_ms,
                "timestamp": timestamp,
                "camera_id": camera_id,
                "source_model": "seatbelt",
            }

            if detection_queue.full():
                try:
                    detection_queue.get_nowait()
                except Exception:
                    pass
            detection_queue.put_nowait(payload)

            del frame

        except ValueError as e:
            logger.error("[SEATBELT] Item descartado por contrato/metadados inválidos: %s", e)
        except Exception as e:
            logger.error("[SEATBELT] Erro: %s", e)
            time.sleep(1)
