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
def get_stats(db: Session = Depends(get_db)):
    """Métricas gerais para o dashboard com validações de acurácia (TCC) e contagem de veículos."""
    today = datetime.now(tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    total = db.query(func.count(DetectionModel.id)).scalar() or 0
    today_count = db.query(func.count(DetectionModel.id)).filter(
        DetectionModel.timestamp >= today
    ).scalar() or 0

    # Por categoria
    by_category_rows = (
        db.query(DetectionModel.category, func.count(DetectionModel.id))
        .group_by(DetectionModel.category)
        .all()
    )
    by_category = {row[0] or "other": row[1] for row in by_category_rows}

    # Por label (top 15)
    by_label_rows = (
        db.query(DetectionModel.label, func.count(DetectionModel.id))
        .group_by(DetectionModel.label)
        .order_by(func.count(DetectionModel.id).desc())
        .limit(15)
        .all()
    )
    by_label = {row[0]: row[1] for row in by_label_rows}

    # Última detecção
    last = (
        db.query(DetectionModel.timestamp)
        .order_by(DetectionModel.timestamp.desc())
        .first()
    )
    last_detection = last[0].isoformat() if last else None

    # Câmeras ativas
    cameras = [
        r[0] for r in db.query(DetectionModel.camera_id).distinct().all()
    ]

    # Validação humana (% de acerto do TCC)
    correct_count = db.query(func.count(DetectionModel.id)).filter(DetectionModel.is_correct == True).scalar() or 0
    incorrect_count = db.query(func.count(DetectionModel.id)).filter(DetectionModel.is_correct == False).scalar() or 0
    total_validated = correct_count + incorrect_count
    accuracy = round((correct_count / total_validated) * 100, 1) if total_validated > 0 else None

    # Contagem total de veículos (veículos + motos)
    vehicle_counter = by_category.get("vehicle", 0) + by_category.get("motorcycle", 0)

    return {
        "total_detections": total,
        "detections_today": today_count,
        "by_category": by_category,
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
            "vehicles":            by_category.get("vehicle", 0),
            "persons":             by_category.get("person", 0),
            "motorcycles":         by_category.get("motorcycle", 0),
            "helmet_violations":   by_category.get("helmet_violation", 0),
            "seatbelt_violations": by_category.get("seatbelt_violation", 0),
            "seatbelt_ok":         by_category.get("seatbelt_ok", 0),
        },
    }


@router.get("/timeline")
def get_timeline(hours: int = Query(default=24, ge=1, le=168), db: Session = Depends(get_db)):
    """Detecções agrupadas por hora nas últimas N horas."""
    since = datetime.now(tz=timezone.utc) - timedelta(hours=hours)

    rows = db.execute(
        text("""
            SELECT strftime('%Y-%m-%dT%H:00', timestamp) AS hour, COUNT(*) AS cnt
            FROM detections
            WHERE timestamp >= :since
            GROUP BY hour
            ORDER BY hour
        """),
        {"since": since.isoformat()},
    ).fetchall()

    labels = [r[0] for r in rows]
    data = [r[1] for r in rows]

    return {"labels": labels, "data": data}


@router.get("/heatmap")
def get_heatmap(db: Session = Depends(get_db)):
    """Agrega a contagem de detecções por dia da semana (0=Dom, 6=Sáb) e hora do dia (0-23)."""
    rows = db.execute(
        text("""
            SELECT 
                CAST(strftime('%w', timestamp) AS INTEGER) AS day_of_week,
                CAST(strftime('%H', timestamp) AS INTEGER) AS hour_of_day,
                COUNT(*) AS cnt
            FROM detections
            GROUP BY day_of_week, hour_of_day
            ORDER BY day_of_week, hour_of_day
        """)
    ).fetchall()

    # Formato para Apache ECharts Heatmap: [[hour, day, count], ...]
    data = [[r[1], r[0], r[2]] for r in rows]
    return {"data": data}



@router.get("/detections")
def get_detections(
    limit: int = Query(default=30, ge=1, le=200),
    category: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Últimas detecções com metadados e status de validação."""
    query = db.query(DetectionModel).order_by(DetectionModel.timestamp.desc())
    if category:
        query = query.filter(DetectionModel.category == category)
    items = query.limit(limit).all()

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
        "total": db.query(func.count(DetectionModel.id)).scalar() or 0,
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
def reset_all_data(db: Session = Depends(get_db)):
    """Limpa todas as detecções do banco de dados e reseta contadores para o TCC."""
    try:
        num_deleted = db.query(DetectionModel).delete()
        db.commit()

        # Reseta estado do ao vivo se estiver importado
        try:
            from api.live import _live_state, _state_lock
            with _state_lock:
                _live_state["frames_processed"] = 0
                _live_state["total_detections_live"] = 0
                _live_state["vehicle_count_live"] = 0
                _live_state["last_detections"] = []
        except Exception:
            pass

        return {
            "status": "reset_success",
            "deleted_records": num_deleted,
            "message": "Dados zerados com sucesso para demonstração do TCC.",
        }
    except Exception as e:
        db.rollback()
        return JSONResponse(status_code=500, content={"detail": f"Erro ao zerar banco: {e}"})
