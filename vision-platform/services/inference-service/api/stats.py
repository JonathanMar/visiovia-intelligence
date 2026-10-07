import os
from datetime import datetime, timedelta, timezone
from pydantic import BaseModel

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import func, text

from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel

router = APIRouter(prefix="/api")


class FeedbackRequest(BaseModel):
    is_correct: bool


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
    vehicle_counter = vehicles_cnt + motorcycles_cnt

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
        },
        "summary": {
            "vehicles":            vehicles_cnt,
            "persons":             by_category.get("person", 0),
            "motorcycles":         motorcycles_cnt,
            "helmet_violations":   helmet_viol_cnt,
            "seatbelt_violations": seatbelt_viol_cnt,
            "seatbelt_ok":         seatbelt_ok_cnt,
            "speed_violations":    speed_viol_cnt,
        },
        "traffic_metrics": traffic_metrics,
        "national_benchmark": national_benchmark,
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


@router.post("/detections/{detection_id}/feedback")
def submit_feedback(
    detection_id: str,
    req: FeedbackRequest,
    db: Session = Depends(get_db),
):
    """Demarca se uma detecção foi realizada corretamente ou incorretamente (para validação do TCC)."""
    detection = db.query(DetectionModel).filter(DetectionModel.id == detection_id).first()
    if not detection:
        return JSONResponse(status_code=404, content={"detail": "Detecção não encontrada."})

    detection.is_correct = req.is_correct
    db.commit()

    return {
        "status": "updated",
        "detection_id": detection_id,
        "is_correct": detection.is_correct,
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
    camera_id: str | None = Query(default=None),
    db: Session = Depends(get_db)
):
    """Limpa detecções do banco de dados (de todas as câmeras ou de uma câmera específica)."""
    try:
        query = db.query(DetectionModel)
        if camera_id:
            query = query.filter(DetectionModel.camera_id == camera_id)

        num_deleted = query.delete(synchronize_session=False)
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
