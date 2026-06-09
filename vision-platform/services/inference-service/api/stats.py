import os
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import func, text, desc

from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel, FrameSnapshotModel

router = APIRouter(prefix="/api")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ──────────────────────────────────────────────────────────────────────────────
# /api/stats — métricas gerais
# ──────────────────────────────────────────────────────────────────────────────

@router.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    """
    Métricas gerais para o dashboard.

    Agrega contagens de detecções individuais e dados dos snapshots de frame.
    """
    today = datetime.now(tz=timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    ).replace(tzinfo=None)

    total = db.query(func.count(DetectionModel.id)).scalar() or 0
    today_count = (
        db.query(func.count(DetectionModel.id))
        .filter(DetectionModel.timestamp >= today)
        .scalar() or 0
    )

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

    # Totais de snapshots (contagem consolidada por categoria)
    snap_totals = db.query(
        func.sum(FrameSnapshotModel.persons).label("persons"),
        func.sum(FrameSnapshotModel.vehicles).label("vehicles"),
        func.sum(FrameSnapshotModel.motorcycles).label("motorcycles"),
        func.sum(FrameSnapshotModel.animals).label("animals"),
        func.sum(FrameSnapshotModel.helmet_violations).label("helmet_violations"),
        func.count(FrameSnapshotModel.id).label("frames_processed"),
    ).one()

    return {
        "total_detections":   total,
        "detections_today":   today_count,
        "by_category":        by_category,
        "by_label":           by_label,
        "cameras":            cameras,
        "last_detection":     last_detection,
        # Totais consolidados a partir dos snapshots de frame
        "summary": {
            "persons":           int(snap_totals.persons or 0),
            "vehicles":          int(snap_totals.vehicles or 0),
            "motorcycles":       int(snap_totals.motorcycles or 0),
            "animals":           int(snap_totals.animals or 0),
            "helmet_violations": int(snap_totals.helmet_violations or 0),
            "frames_processed":  int(snap_totals.frames_processed or 0),
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
# /api/timeline — detecções por hora
# ──────────────────────────────────────────────────────────────────────────────

@router.get("/timeline")
def get_timeline(
    hours: int = Query(default=24, ge=1, le=168),
    db: Session = Depends(get_db),
):
    """Detecções agrupadas por hora nas últimas N horas."""
    since = datetime.now(tz=timezone.utc).replace(tzinfo=None) - timedelta(hours=hours)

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

    return {"labels": [r[0] for r in rows], "data": [r[1] for r in rows]}


# ──────────────────────────────────────────────────────────────────────────────
# /api/detections — últimas detecções individuais
# ──────────────────────────────────────────────────────────────────────────────

@router.get("/detections")
def get_detections(
    limit: int = Query(default=30, ge=1, le=200),
    category: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Últimas detecções individuais com metadados."""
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


# ──────────────────────────────────────────────────────────────────────────────
# /api/snapshots — contagens consolidadas por frame
# ──────────────────────────────────────────────────────────────────────────────

@router.get("/snapshots")
def get_snapshots(
    limit: int = Query(default=50, ge=1, le=500),
    camera_id: str | None = Query(default=None),
    violations_only: bool = Query(default=False, description="Retorna apenas frames com violação de capacete"),
    db: Session = Depends(get_db),
):
    """
    Snapshots de contagem por frame processado.

    Cada snapshot representa um frame analisado pelo pipeline COCO, com:
    - Quantidade de pessoas, veículos, motocicletas, animais detectados
    - Número de violações de capacete confirmadas pelo modelo de helmet
    - Caminho do frame JPEG salvo (quando há violação ou SAVE_FRAMES=true)
    """
    query = db.query(FrameSnapshotModel).order_by(
        desc(FrameSnapshotModel.timestamp)
    )
    if camera_id:
        query = query.filter(FrameSnapshotModel.camera_id == camera_id)
    if violations_only:
        query = query.filter(FrameSnapshotModel.helmet_violations > 0)

    items = query.limit(limit).all()
    total = db.query(func.count(FrameSnapshotModel.id)).scalar() or 0
    violations_total = (
        db.query(func.sum(FrameSnapshotModel.helmet_violations)).scalar() or 0
    )

    return {
        "total_frames":      total,
        "total_violations":  int(violations_total),
        "items": [
            {
                "frame_id":         s.frame_id,
                "timestamp":        s.timestamp.isoformat() if s.timestamp else None,
                "camera_id":        s.camera_id,
                "persons":          s.persons,
                "vehicles":         s.vehicles,
                "motorcycles":      s.motorcycles,
                "animals":          s.animals,
                "others":           s.others,
                "total":            s.total,
                "helmet_violations": s.helmet_violations,
                "has_frame":        s.frame_path is not None,
                "latency_ms":       s.latency_ms,
            }
            for s in items
        ],
    }


# ──────────────────────────────────────────────────────────────────────────────
# /api/violations — frames de infração com evidência salva
# ──────────────────────────────────────────────────────────────────────────────

@router.get("/violations")
def get_violations(
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db),
):
    """
    Retorna as últimas violações de capacete confirmadas,
    com referência ao frame de evidência salvo.
    """
    items = (
        db.query(FrameSnapshotModel)
        .filter(FrameSnapshotModel.helmet_violations > 0)
        .order_by(desc(FrameSnapshotModel.timestamp))
        .limit(limit)
        .all()
    )

    return {
        "total": db.query(func.count(FrameSnapshotModel.id))
                   .filter(FrameSnapshotModel.helmet_violations > 0)
                   .scalar() or 0,
        "items": [
            {
                "frame_id":          s.frame_id,
                "timestamp":         s.timestamp.isoformat() if s.timestamp else None,
                "camera_id":         s.camera_id,
                "helmet_violations": s.helmet_violations,
                "motorcycles":       s.motorcycles,
                "has_evidence_frame": s.frame_path is not None,
            }
            for s in items
        ],
    }


# ──────────────────────────────────────────────────────────────────────────────
# /api/frames/{detection_id} — frame de uma detecção individual
# ──────────────────────────────────────────────────────────────────────────────

@router.get("/frames/{detection_id}")
def get_frame(detection_id: str, db: Session = Depends(get_db)):
    """Retorna o frame JPEG associado a uma detecção individual."""
    detection = (
        db.query(DetectionModel)
        .filter(DetectionModel.id == detection_id)
        .first()
    )

    if not detection or not detection.frame_path:
        return JSONResponse(status_code=404, content={"detail": "Frame não encontrado"})

    if not os.path.exists(detection.frame_path):
        return JSONResponse(status_code=404, content={"detail": "Arquivo de frame não existe no disco"})

    return FileResponse(
        detection.frame_path,
        media_type="image/jpeg",
        filename=f"frame_{detection_id}.jpg",
    )


# ──────────────────────────────────────────────────────────────────────────────
# /api/violations/{frame_id}/frame — frame de evidência de violação
# ──────────────────────────────────────────────────────────────────────────────

@router.get("/violations/{frame_id}/frame")
def get_violation_frame(frame_id: str, db: Session = Depends(get_db)):
    """Retorna o frame JPEG de evidência de uma violação de capacete."""
    snapshot = (
        db.query(FrameSnapshotModel)
        .filter(
            FrameSnapshotModel.frame_id == frame_id,
            FrameSnapshotModel.helmet_violations > 0,
        )
        .first()
    )

    if not snapshot or not snapshot.frame_path:
        return JSONResponse(status_code=404, content={"detail": "Frame de violação não encontrado"})

    if not os.path.exists(snapshot.frame_path):
        return JSONResponse(status_code=404, content={"detail": "Arquivo não existe no disco"})

    return FileResponse(
        snapshot.frame_path,
        media_type="image/jpeg",
        filename=f"violation_{frame_id}.jpg",
    )
