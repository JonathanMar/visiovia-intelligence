import os
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import func, text

from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel

router = APIRouter(prefix="/api")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    """Métricas gerais para o dashboard."""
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

    return {
        "total_detections": total,
        "detections_today": today_count,
        "by_category": by_category,
        "by_label": by_label,
        "cameras": cameras,
        "last_detection": last_detection,
        "summary": {
            "vehicles":         by_category.get("vehicle", 0),
            "persons":          by_category.get("person", 0),
            "motorcycles":      by_category.get("motorcycle", 0),
            "helmet_violations": by_category.get("helmet_violation", 0),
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


@router.get("/detections")
def get_detections(
    limit: int = Query(default=30, ge=1, le=200),
    category: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Últimas detecções com metadados."""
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
            }
            for d in items
        ],
        "total": db.query(func.count(DetectionModel.id)).scalar() or 0,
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
