import os
import uuid
import shutil
from datetime import datetime, timedelta, timezone
from pydantic import BaseModel

from fastapi import APIRouter, Depends, Query, Request, UploadFile, File, HTTPException
from core.input_safety import clean_label, clean_text
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import func, text
import numpy as np
import logging

logger = logging.getLogger(__name__)

from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel
from core.settings import settings
from core.auth_middleware import current_user
from infrastructure.auth_service import audit

router = APIRouter(prefix="/api")

# Diretório para uploads de teste
UPLOAD_DIR = os.environ.get("UPLOAD_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


class FeedbackRequest(BaseModel):
    is_correct: bool
    corrected_label: str | None = None
    corrected_category: str | None = None
    corrected_bbox: list[float] | None = None  # [x1,y1,x2,y2] normalizado 0-1
    notes: str | None = None


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/stats")
def get_stats(
    camera_id: str | None = Query(default=None),
    db: Session = Depends(get_db)
):
    """Métricas gerais, matemáticas de tráfego, benchmark nacional (SENATRAN/DNIT) e per-câmera."""
    today = datetime.now(tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    query_base = db.query(DetectionModel)
    if camera_id:
        query_base = query_base.filter(DetectionModel.camera_id == camera_id)

    total = query_base.count() or 0
    today_count = query_base.filter(DetectionModel.timestamp >= today).count() or 0

    # Por categoria (filtrado por câmera)
    by_cat_q = db.query(DetectionModel.category, func.count(DetectionModel.id))
    if camera_id:
        by_cat_q = by_cat_q.filter(DetectionModel.camera_id == camera_id)
    by_category_rows = by_cat_q.group_by(DetectionModel.category).all()
    by_category = {row[0] or "other": row[1] for row in by_category_rows}

    # Distribuição global por câmera
    by_cam_rows = db.query(DetectionModel.camera_id, func.count(DetectionModel.id)).group_by(DetectionModel.camera_id).all()
    by_camera = {row[0] or "desconhecida": row[1] for row in by_cam_rows}

    # Por label (top 15)
    by_lbl_q = db.query(DetectionModel.label, func.count(DetectionModel.id))
    if camera_id:
        by_lbl_q = by_lbl_q.filter(DetectionModel.camera_id == camera_id)
    by_label_rows = by_lbl_q.group_by(DetectionModel.label).order_by(func.count(DetectionModel.id).desc()).limit(15).all()
    by_label = {row[0]: row[1] for row in by_label_rows}

    # Última detecção
    last_q = db.query(DetectionModel.timestamp)
    if camera_id:
        last_q = last_q.filter(DetectionModel.camera_id == camera_id)
    last = last_q.order_by(DetectionModel.timestamp.desc()).first()
    last_detection = last[0].isoformat() if last else None

    # Câmeras ativas no banco
    cameras = [r[0] for r in db.query(DetectionModel.camera_id).distinct().all() if r[0]]

    # Validação humana (% de acerto do TCC)
    val_q = db.query(DetectionModel)
    if camera_id:
        val_q = val_q.filter(DetectionModel.camera_id == camera_id)
    correct_count = val_q.filter(DetectionModel.is_correct == True).count() or 0
    incorrect_count = val_q.filter(DetectionModel.is_correct == False).count() or 0
    total_validated = correct_count + incorrect_count
    accuracy = round((correct_count / total_validated) * 100, 1) if total_validated > 0 else None

    # Contagem total de veículos
    vehicles_cnt = by_category.get("vehicle", 0)
    motorcycles_cnt = by_category.get("motorcycle", 0)
    # Preferência: travessias únicas da linha virtual (mesmo número do contador do Live).
    # Sem registros de travessia (dados antigos/upload), mantém a regra anterior.
    crossing_cnt = query_base.filter(DetectionModel.source_model == "radar-crossing").count() or 0
    vehicle_counter = crossing_cnt if crossing_cnt else vehicles_cnt + motorcycles_cnt

    # --- MÉTRICAS MATEMÁTICAS & ENGENHARIA DE TRÁFEGO ---
    speed_viol_cnt = by_category.get("speed_violation", 0)
    helmet_viol_cnt = by_category.get("helmet_violation", 0)
    seatbelt_viol_cnt = by_category.get("seatbelt_violation", 0)
    seatbelt_ok_cnt = by_category.get("seatbelt_ok", 0)

    # Taxas (%)
    speed_violation_rate = round((speed_viol_cnt / vehicle_counter) * 100, 2) if vehicle_counter > 0 else 0.0
    helmet_ok_cnt = max(0, motorcycles_cnt - helmet_viol_cnt)
    helmet_compliance_rate = round((helmet_ok_cnt / motorcycles_cnt) * 100, 1) if motorcycles_cnt > 0 else 100.0

    seatbelt_total = seatbelt_ok_cnt + seatbelt_viol_cnt
    seatbelt_compliance_rate = round((seatbelt_ok_cnt / seatbelt_total) * 100, 1) if seatbelt_total > 0 else 100.0

    # Emissão estimada de CO2 (kg) — CETESB: ~150g/km (leves), ~80g/km (motos)
    co2_emissions_kg = round((vehicles_cnt * 0.150) + (motorcycles_cnt * 0.080), 2)

    # --- COMPARATIVO COM BENCHMARK NACIONAL (SENATRAN / DNIT / CETESB) ---
    national_benchmark = {
        "helmet_compliance": {
            "local": helmet_compliance_rate,
            "national_avg": 94.5,
            "status": "Conforme" if helmet_compliance_rate >= 94.5 else "Abaixo da Média",
            "unit": "%"
        },
        "speed_violation_rate": {
            "local": speed_violation_rate,
            "national_avg": 4.2,
            "status": "Baixo Risco" if speed_violation_rate <= 4.2 else "Alerta de Velocidade",
            "unit": "%"
        },
        "seatbelt_compliance": {
            "local": seatbelt_compliance_rate,
            "national_avg": 79.4,
            "status": "Conforme" if seatbelt_compliance_rate >= 79.4 else "Abaixo da Média",
            "unit": "%"
        },
        "co2_avg_per_km": {
            "local_g_per_veh": 142.0,
            "national_avg": 145.0,
            "unit": "g/km"
        }
    }

    traffic_metrics = {
        "speed_violation_rate_pct": speed_violation_rate,
        "helmet_compliance_rate_pct": helmet_compliance_rate,
        "seatbelt_compliance_rate_pct": seatbelt_compliance_rate,
        "co2_emissions_kg": co2_emissions_kg,
        "estimated_headway_sec": round(3600 / max(1, vehicle_counter), 1) if vehicle_counter > 0 else 0,
    }

    # ── Métricas de Velocidade (Radar Virtual) ──────────────────────────────────
    speed_q = db.query(DetectionModel.speed_kmh).filter(DetectionModel.speed_kmh.isnot(None))
    if camera_id:
        speed_q = speed_q.filter(DetectionModel.camera_id == camera_id)
    speeds = [r[0] for r in speed_q.all() if r[0] is not None and r[0] > 0]

    avg_speed = round(float(np.mean(speeds)), 1) if speeds else 0.0
    max_speed = round(float(np.max(speeds)), 1) if speeds else 0.0
    min_speed = round(float(np.min(speeds)), 1) if speeds else 0.0
    p95_speed = round(float(np.percentile(speeds, 95)), 1) if speeds else 0.0

    # Veículos únicos (por track_id)
    unique_vehicles_q = db.query(DetectionModel.track_id).filter(DetectionModel.track_id.isnot(None))
    if camera_id:
        unique_vehicles_q = unique_vehicles_q.filter(DetectionModel.camera_id == camera_id)
    unique_vehicles = len(set(r[0] for r in unique_vehicles_q.all() if r[0]))

    # ── Feedback Pendente ────────────────────────────────────────────────
    pending_q = db.query(DetectionModel).filter(DetectionModel.is_correct.is_(None))
    if camera_id:
        pending_q = pending_q.filter(DetectionModel.camera_id == camera_id)
    pending_count = pending_q.count() or 0

    # ── Precisão por categoria (feedback humano) ─────────────────────────
    val_by_cat_q = db.query(DetectionModel.category, DetectionModel.is_correct, func.count(DetectionModel.id))
    if camera_id:
        val_by_cat_q = val_by_cat_q.filter(DetectionModel.camera_id == camera_id)
    val_by_cat_rows = val_by_cat_q.group_by(DetectionModel.category, DetectionModel.is_correct).all()
    val_by_category = {}
    for cat, is_correct, cnt in val_by_cat_rows:
        cat = cat or "other"
        if cat not in val_by_category:
            val_by_category[cat] = {"correct": 0, "incorrect": 0, "total": 0}
        if is_correct is True:
            val_by_category[cat]["correct"] = cnt
        elif is_correct is False:
            val_by_category[cat]["incorrect"] = cnt
        val_by_category[cat]["total"] = val_by_category[cat]["correct"] + val_by_category[cat]["incorrect"]

    # ── Confiança média por categoria ────────────────────────────────────
    conf_q = db.query(DetectionModel.category, func.avg(DetectionModel.confidence))
    if camera_id:
        conf_q = conf_q.filter(DetectionModel.camera_id == camera_id)
    conf_rows = conf_q.group_by(DetectionModel.category).all()
    avg_confidence = {row[0] or "other": round(float(row[1]), 4) for row in conf_rows}

    return {
        "total_detections": total,
        "detections_today": today_count,
        "selected_camera": camera_id,
        "by_category": by_category,
        "by_camera": by_camera,
        "by_label": by_label,
        "cameras": cameras,
        "last_detection": last_detection,
        "vehicle_counter": vehicle_counter,
        "validation": {
            "accuracy_percentage": accuracy,
            "correct_count": correct_count,
            "incorrect_count": incorrect_count,
            "total_validated": total_validated,
            "pending_count": pending_count,
        },
        "summary": {
            "vehicles":            vehicles_cnt,
            "persons":             by_category.get("person", 0),
            "motorcycles":         motorcycles_cnt,
            "helmet_violations":   helmet_viol_cnt,
            "seatbelt_violations": seatbelt_viol_cnt,
            "seatbelt_ok":         seatbelt_ok_cnt,
            "speed_violations":    speed_viol_cnt,
            "wrong_way_violations": by_category.get("wrong_way_violation", 0),
            "illegal_parking_violations": by_category.get("illegal_parking_violation", 0),
            "sidewalk_violations": by_category.get("sidewalk_violation", 0),
            "pedestrian_priority_violations": by_category.get("pedestrian_priority_violation", 0),
            "crosswalk_stop_violations": by_category.get("crosswalk_stop_violation", 0),
            "moto_overload_violations": by_category.get("moto_overload_violation", 0),
            "forbidden_crossing_violations": by_category.get("forbidden_crossing_violation", 0),
            "stop_sign_violations": by_category.get("stop_sign_violation", 0),
            "bike_lane_violations": by_category.get("bike_lane_violation", 0),
            "bus_lane_violations": by_category.get("bus_lane_violation", 0),
            "bus_stop_violations": by_category.get("bus_stop_violation", 0),
            "intersection_block_violations": by_category.get("intersection_block_violation", 0),
            "solid_line_violations": by_category.get("solid_line_violation", 0),
            "red_light_violations": by_category.get("red_light_violation", 0),
        },
        "traffic_metrics": traffic_metrics,
        "national_benchmark": national_benchmark,
        "radar_metrics": {
            "avg_speed_kmh": avg_speed,
            "max_speed_kmh": max_speed,
            "min_speed_kmh": min_speed,
            "p95_speed_kmh": p95_speed,
            "unique_vehicles": unique_vehicles,
        },
        "validation_by_category": val_by_category,
        "avg_confidence_by_category": avg_confidence,
    }


@router.get("/timeline")
def get_timeline(
    hours: int = Query(default=24, ge=1, le=168),
    camera_id: str | None = Query(default=None),
    db: Session = Depends(get_db)
):
    """Detecções agrupadas por hora nas últimas N horas."""
    since = datetime.now(tz=timezone.utc) - timedelta(hours=hours)

    query_str = """
        SELECT strftime('%Y-%m-%dT%H:00', timestamp) AS hour, COUNT(*) AS cnt
        FROM detections
        WHERE timestamp >= :since
    """
    params = {"since": since.isoformat()}
    if camera_id:
        query_str += " AND camera_id = :camera_id"
        params["camera_id"] = camera_id

    query_str += " GROUP BY hour ORDER BY hour"

    rows = db.execute(text(query_str), params).fetchall()

    labels = [r[0] for r in rows]
    data = [r[1] for r in rows]

    return {"labels": labels, "data": data}


@router.get("/heatmap")
def get_heatmap(
    camera_id: str | None = Query(default=None),
    db: Session = Depends(get_db)
):
    """Agrega a contagem de detecções por dia da semana (0=Dom, 6=Sáb) e hora do dia (0-23)."""
    query_str = """
        SELECT 
            CAST(strftime('%w', timestamp) AS INTEGER) AS day_of_week,
            CAST(strftime('%H', timestamp) AS INTEGER) AS hour_of_day,
            COUNT(*) AS cnt
        FROM detections
    """
    params = {}
    if camera_id:
        query_str += " WHERE camera_id = :camera_id"
        params["camera_id"] = camera_id

    query_str += " GROUP BY day_of_week, hour_of_day ORDER BY day_of_week, hour_of_day"

    rows = db.execute(text(query_str), params).fetchall()

    # Formato para Apache ECharts Heatmap: [[hour, day, count], ...]
    data = [[r[1], r[0], r[2]] for r in rows]
    return {"data": data}


@router.get("/detections")
def get_detections(
    limit: int = Query(default=30, ge=1, le=200),
    category: str | None = Query(default=None),
    camera_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Últimas detecções com metadados e status de validação."""
    query = db.query(DetectionModel).order_by(DetectionModel.timestamp.desc())
    if category:
        query = query.filter(DetectionModel.category == category)
    if camera_id:
        query = query.filter(DetectionModel.camera_id == camera_id)

    items = query.limit(limit).all()

    total_q = db.query(func.count(DetectionModel.id))
    if camera_id:
        total_q = total_q.filter(DetectionModel.camera_id == camera_id)

    return {
        "items": [
            {
                "id":           d.id,
                "timestamp":    d.timestamp.isoformat() if d.timestamp else None,
                "label":        d.label,
                "category":     d.category,
                "confidence":   d.confidence,
                "bbox":         d.bbox,
                "camera_id":    d.camera_id,
                "source_model": d.source_model,
                "has_frame":    d.frame_path is not None,
                "is_correct":   d.is_correct,
            }
            for d in items
        ],
        "total": total_q.scalar() or 0,
    }


def _yolo_line_from_bbox(bbox, class_id=0):
    # bbox normalized [x1,y1,x2,y2]
    x1,y1,x2,y2 = [max(0.0, min(1.0, float(v))) for v in bbox]
    w = max(0.0, x2-x1); h = max(0.0, y2-y1)
    cx = x1 + w/2; cy = y1 + h/2
    return f"{int(class_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _export_validation_sample(detection, req: FeedbackRequest):
    """Exporta amostra validada para pasta de retreino."""
    # base em <repo>/models_local/validation (mesmo nível dos modelos)
    repo_root = getattr(settings, "_REPO_ROOT", None) or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    base = os.path.join(repo_root, "models_local", "validation")
    # Remarcar (correto -> incorreto, ou outra categoria): apaga a amostra anterior desta detecção,
    # senão ficam duas versões contraditórias e o conjunto de teste pode ler a velha
    import glob as _glob
    did = _glob.escape(str(getattr(detection, "id", "") or ""))
    olds = [] if not did else (_glob.glob(os.path.join(base, "*", "*", f"{did}.json"))
                               + _glob.glob(os.path.join(base, "*", "*", "images", f"{did}.*"))
                               + _glob.glob(os.path.join(base, "*", "*", "labels", f"{did}.txt")))
    for old in olds:
        try:
            os.remove(old)
        except OSError:
            pass
    from api.test_sets import slugify
    cat = slugify(req.corrected_category or detection.category or detection.label or "") or "uncategorized"
    status = "correto" if req.is_correct else "incorreto"
    out_dir = os.path.join(base, cat, status)
    base_real = os.path.realpath(base)
    if os.path.commonpath([base_real, os.path.realpath(out_dir)]) != base_real:
        raise ValueError("pasta de exportação fora da base")
    img_dir = os.path.join(out_dir, "images")
    lbl_dir = os.path.join(out_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    src = detection.frame_path
    if not src or not os.path.exists(src):
        return None
    # Prefere a imagem limpa (sem caixas desenhadas) para retreino
    from infrastructure.storage.frame_storage import original_path_for
    if os.path.exists(original_path_for(src)):
        src = original_path_for(src)
    ext = os.path.splitext(src)[1] or ".jpg"
    name = f"{detection.id}{ext}"
    dst = os.path.join(img_dir, name)
    if not os.path.exists(dst):
        import shutil
        shutil.copy2(src, dst)

    bbox = req.corrected_bbox or detection.bbox
    class_map = {
        "helmet_violation": 1, "no_helmet": 1, "without_helmet": 1, "BikesNoHelmets": 1,
        "helmet": 0, "with_helmet": 0, "BikesHelmets": 0, "motorcycle": 0,
        "seatbelt_violation": 0, "person_no_seatbelt": 0, "no_seatbelt": 0,
        "seatbelt_ok": 1, "person_seatbelt": 1, "with_seatbelt": 1,
    }
    class_id = class_map.get(req.corrected_label or detection.label or cat, 0)
    meta = {
        "id": detection.id,
        "timestamp": detection.timestamp.isoformat() if detection.timestamp else None,
        "camera_id": detection.camera_id,
        "original_label": detection.pred_label or detection.label,
        "original_category": detection.pred_category or detection.category,
        "original_bbox": detection.pred_bbox or detection.bbox,
        "original_confidence": detection.confidence,
        "is_correct": req.is_correct,
        "corrected_label": req.corrected_label,
        "corrected_category": req.corrected_category,
        "corrected_bbox": req.corrected_bbox,
        "notes": req.notes,
        "image": name,
    }
    meta_path = os.path.join(out_dir, f"{detection.id}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        import json
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if bbox and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        lbl_path = os.path.join(lbl_dir, f"{detection.id}.txt")
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write(_yolo_line_from_bbox(bbox, class_id) + "\n")

    return {"dir": out_dir, "image": dst, "meta": meta_path}


@router.post("/detections/{detection_id}/feedback")
def submit_feedback(
    detection_id: str,
    req: FeedbackRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    """Registra validação humana. Se bbox corrigido for informado, exporta amostra para retreino."""
    req.corrected_label = clean_label(req.corrected_label, "corrected_label")
    req.corrected_category = clean_label(req.corrected_category, "corrected_category")
    req.notes = clean_text(req.notes, "notes", 500)
    detection = db.query(DetectionModel).filter(DetectionModel.id == detection_id).first()
    if not detection:
        return JSONResponse(status_code=404, content={"detail": "Detecção não encontrada."})

    if detection.pred_category is None and detection.pred_label is None:
        # Guarda a predição original antes de aplicar correções (matriz de confusão).
        detection.pred_label = detection.label
        detection.pred_category = detection.category
        detection.pred_bbox = detection.bbox
    detection.is_correct = req.is_correct
    if req.corrected_bbox and len(req.corrected_bbox) == 4:
        detection.bbox = req.corrected_bbox
    if req.corrected_label:
        detection.label = req.corrected_label
    if req.corrected_category:
        detection.category = req.corrected_category
    # Autoria da validação (login): quem validou e quando; a trilha de auditoria guarda o histórico
    user = current_user(request)
    detection.validated_by = user["username"] if user else None
    detection.validated_at = datetime.utcnow()
    if user:
        audit(db, user["username"], "validation", {
            "deteccao": detection_id, "correta": req.is_correct, "categoria": detection.category,
            "classe_corrigida": req.corrected_category or req.corrected_label or None,
        }, request.client.host if request.client else None, commit=False)
    db.commit()

    export_info = None
    try:
        export_info = _export_validation_sample(detection, req)
    except Exception as e:
        logger.warning("[FEEDBACK] Falha ao exportar amostra de validação: %s", e)

    return {
        "status": "updated",
        "detection_id": detection_id,
        "is_correct": detection.is_correct,
        "validated_by": detection.validated_by,
        "validated_at": detection.validated_at.isoformat() if detection.validated_at else None,
        "exported": export_info is not None,
        "export_dir": (os.path.relpath(export_info["dir"], settings._REPO_ROOT)
                       if export_info and export_info.get("dir") else None),
    }


@router.get("/detections/review-queue")
def get_review_queue(
    limit: int = Query(default=50, ge=1, le=500),
    only_pending: bool = Query(default=True),
    camera_id: str | None = Query(default=None),
    category: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Fila de validação (prioriza itens com frame)."""
    query = db.query(DetectionModel).filter(DetectionModel.frame_path.isnot(None))
    if only_pending:
        query = query.filter(DetectionModel.is_correct.is_(None))
    if camera_id:
        query = query.filter(DetectionModel.camera_id == camera_id)
    if category:
        query = query.filter(DetectionModel.category == category)
    items = query.order_by(DetectionModel.timestamp.desc()).limit(limit).all()
    return {"items": [
        {
            "id": d.id,
            "timestamp": d.timestamp.isoformat() if d.timestamp else None,
            "label": d.label,
            "category": d.category,
            "confidence": d.confidence,
            "bbox": d.bbox,
            "camera_id": d.camera_id,
            "has_frame": d.frame_path is not None,
            "is_correct": d.is_correct,
            "validated_by": d.validated_by,
        } for d in items
    ], "total": len(items)}


# Rota com parâmetro: precisa ficar DEPOIS de qualquer GET /detections/<nome fixo> (ex.: review-queue),
# senão engole a rota fixa
@router.get("/detections/{detection_id}")
def get_detection(detection_id: str, db: Session = Depends(get_db)):
    """Uma detecção (mesmos campos da fila de validação): abrir uma já validada para revisar."""
    d = db.query(DetectionModel).filter(DetectionModel.id == detection_id).first()
    if not d:
        return JSONResponse(status_code=404, content={"detail": "Detecção não encontrada."})
    return {
        "id": d.id,
        "timestamp": d.timestamp.isoformat() if d.timestamp else None,
        "label": d.label,
        "category": d.category,
        "confidence": d.confidence,
        "bbox": d.bbox,
        "camera_id": d.camera_id,
        "has_frame": d.frame_path is not None,
        "is_correct": d.is_correct,
        "validated_by": d.validated_by,
    }


@router.get("/frames/{detection_id}")
def get_frame(detection_id: str, db: Session = Depends(get_db)):
    """Retorna o frame JPEG associado a uma detecção."""
    detection = db.query(DetectionModel).filter(DetectionModel.id == detection_id).first()

    if not detection or not detection.frame_path:
        return JSONResponse(status_code=404, content={"detail": "Frame não encontrado"})

    if not os.path.exists(detection.frame_path):
        return JSONResponse(status_code=404, content={"detail": "Arquivo de frame não existe"})

    return FileResponse(
        detection.frame_path,
        media_type="image/jpeg",
        filename=f"frame_{detection_id}.jpg",
    )


@router.post("/reset")
def reset_data(
    request: Request,
    camera_id: str | None = Query(default=None),
    db: Session = Depends(get_db)
):
    """Limpa detecções do banco de dados (de todas as câmeras ou de uma câmera específica)."""
    try:
        query = db.query(DetectionModel)
        if camera_id:
            query = query.filter(DetectionModel.camera_id == camera_id)

        num_deleted = query.delete(synchronize_session=False)
        user = current_user(request)
        audit(db, user["username"] if user else None, "data_reset",
              {"camera_id": camera_id, "registros_apagados": num_deleted},
              request.client.host if request.client else None, commit=False)
        db.commit()

        # Reseta estado do ao vivo se for da câmera atual ou reset global
        try:
            from api.live import _live_state, _state_lock
            with _state_lock:
                if not camera_id or _live_state.get("camera_id") == camera_id:
                    _live_state["frames_processed"] = 0
                    _live_state["total_detections_live"] = 0
                    _live_state["vehicle_count_live"] = 0
                    _live_state["last_detections"] = []
        except Exception:
            pass

        msg = f"Dados da câmera '{camera_id}' zerados com sucesso." if camera_id else "Todos os dados de todas as câmeras foram zerados com sucesso."

        return {
            "status": "reset_success",
            "camera_id": camera_id,
            "deleted_records": num_deleted,
            "message": msg,
        }
    except Exception as e:
        db.rollback()
        return JSONResponse(status_code=500, content={"detail": f"Erro ao zerar banco: {e}"})


# ── Endpoints de Velocidade (Radar Virtual) ─────────────────────────────────

@router.get("/violations/speeders")
def get_speed_violators(
    limit: int = Query(default=20, ge=1, le=100),
    camera_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Top N veículos mais rápidos registrados."""
    query = db.query(DetectionModel).filter(DetectionModel.speed_kmh.isnot(None))
    if camera_id:
        query = query.filter(DetectionModel.camera_id == camera_id)

    items = query.order_by(DetectionModel.speed_kmh.desc()).limit(limit).all()

    return {
        "items": [
            {
                "id":           d.id,
                "timestamp":    d.timestamp.isoformat() if d.timestamp else None,
                "label":        d.label,
                "category":     d.category,
                "speed_kmh":    d.speed_kmh,
                "track_id":     d.track_id,
                "camera_id":    d.camera_id,
                "has_frame":    d.frame_path is not None,
                "is_speed_violation": d.speed_kmh is not None and d.speed_kmh > 60.0,
            }
            for d in items
        ],
        "total": query.count(),
    }


@router.get("/timeline/speed")
def get_speed_timeline(
    hours: int = Query(default=24, ge=1, le=168),
    camera_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Velocidade média por hora nas últimas N horas."""
    since = datetime.now(tz=timezone.utc) - timedelta(hours=hours)

    query_str = """
        SELECT strftime('%Y-%m-%dT%H:00', timestamp) AS hour,
               AVG(speed_kmh) AS avg_speed,
               COUNT(*) AS cnt
        FROM detections
        WHERE timestamp >= :since AND speed_kmh IS NOT NULL AND speed_kmh > 0
    """
    params = {"since": since.isoformat()}
    if camera_id:
        query_str += " AND camera_id = :camera_id"
        params["camera_id"] = camera_id

    query_str += " GROUP BY hour ORDER BY hour"

    rows = db.execute(text(query_str), params).fetchall()

    return {
        "labels": [r[0] for r in rows],
        "data": [round(float(r[1]), 1) for r in rows],
        "counts": [r[2] for r in rows],
    }


@router.get("/cameras/comparison")
def get_camera_comparison(
    db: Session = Depends(get_db),
):
    """Comparativo de detecções, violações e validação por câmera."""
    rows = db.execute(text("""
        SELECT
            camera_id,
            COUNT(*) AS total,
            SUM(CASE WHEN category = 'vehicle' THEN 1 ELSE 0 END) AS vehicles,
            SUM(CASE WHEN category = 'motorcycle' THEN 1 ELSE 0 END) AS motorcycles,
            SUM(CASE WHEN category = 'person' THEN 1 ELSE 0 END) AS persons,
            SUM(CASE WHEN category = 'speed_violation' THEN 1 ELSE 0 END) AS speed_violations,
            SUM(CASE WHEN category = 'helmet_violation' THEN 1 ELSE 0 END) AS helmet_violations,
            SUM(CASE WHEN category = 'seatbelt_violation' THEN 1 ELSE 0 END) AS seatbelt_violations,
            SUM(CASE WHEN category = 'wrong_way_violation' THEN 1 ELSE 0 END) AS wrong_way_violations,
            SUM(CASE WHEN category IN ('illegal_parking_violation', 'sidewalk_violation',
                'pedestrian_priority_violation', 'crosswalk_stop_violation', 'moto_overload_violation',
                'forbidden_crossing_violation', 'stop_sign_violation', 'bike_lane_violation',
                'bus_lane_violation', 'bus_stop_violation', 'intersection_block_violation',
                'solid_line_violation', 'red_light_violation')
                THEN 1 ELSE 0 END) AS zone_violations,
            SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) AS correct,
            SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END) AS incorrect,
            AVG(confidence) AS avg_confidence
        FROM detections
        GROUP BY camera_id
        ORDER BY total DESC
    """)).fetchall()

    return {
        "cameras": [
            {
                "camera_id": r[0],
                "total": r[1],
                "vehicles": r[2] or 0,
                "motorcycles": r[3] or 0,
                "persons": r[4] or 0,
                "speed_violations": r[5] or 0,
                "helmet_violations": r[6] or 0,
                "seatbelt_violations": r[7] or 0,
                "wrong_way_violations": r[8] or 0,
                "zone_violations": r[9] or 0,
                "correct": r[10] or 0,
                "incorrect": r[11] or 0,
                "avg_confidence": round(float(r[12]), 4) if r[12] else 0.0,
                "accuracy": round((r[10] / (r[10] + r[11])) * 100, 1)
                if ((r[10] or 0) + (r[11] or 0)) > 0 else None,
            }
            for r in rows
        ]
    }
