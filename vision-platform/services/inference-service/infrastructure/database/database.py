from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, declarative_base
import logging

from core.settings import settings

logger = logging.getLogger(__name__)

engine = create_engine(
    f"sqlite:///{settings.SQLITE_PATH}",
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def enable_sqlite_wal():
    """Ativa WAL mode e PRAGMAs de alto desempenho para o SQLite."""
    @event.listens_for(engine, "connect")
    def _set_wal_mode(dbapi_connection, _):
        cursor = dbapi_connection.cursor()
        # Primeiro o timeout: com ele depois, conexões abertas ao mesmo tempo (painel carregando
        # várias imagens logo após o início) falhavam em "journal_mode" com "database is locked".
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA cache_size=-64000")   # 64MB RAM cache
        cursor.execute("PRAGMA temp_store=MEMORY")    # Temp tables na memória
        cursor.execute("PRAGMA mmap_size=268435456")  # 256MB MMAP I/O
        cursor.close()


def migrate_database():
    """
    Aplica migrações incrementais via ALTER TABLE.
    Seguro de rodar múltiplas vezes — só adiciona colunas ausentes.
    """
    new_columns = {
        "frame_path":   "ALTER TABLE detections ADD COLUMN frame_path TEXT",
        "category":     "ALTER TABLE detections ADD COLUMN category TEXT",
        "source_model": "ALTER TABLE detections ADD COLUMN source_model TEXT",
        "is_correct":   "ALTER TABLE detections ADD COLUMN is_correct BOOLEAN",
        "track_id":     "ALTER TABLE detections ADD COLUMN track_id TEXT",
        "speed_kmh":    "ALTER TABLE detections ADD COLUMN speed_kmh FLOAT",
        "pred_label":    "ALTER TABLE detections ADD COLUMN pred_label TEXT",
        "pred_category": "ALTER TABLE detections ADD COLUMN pred_category TEXT",
        "pred_bbox":     "ALTER TABLE detections ADD COLUMN pred_bbox JSON",
        "validated_by":  "ALTER TABLE detections ADD COLUMN validated_by TEXT",
        "validated_at":  "ALTER TABLE detections ADD COLUMN validated_at DATETIME",
    }
    try:
        with engine.connect() as conn:
            rows = conn.execute(text("PRAGMA table_info(detections)")).fetchall()
            existing = {row[1] for row in rows}
            for col, sql in new_columns.items():
                if col not in existing:
                    conn.execute(text(sql))
                    logger.info("Migração: coluna '%s' adicionada.", col)
            conn.commit()
        backfill_predictions()
    except Exception as e:
        logger.warning("migrate_database: %s", e)


def backfill_predictions(validation_dir: str | None = None) -> int:
    """
    Preenche pred_label/pred_category/pred_bbox dos registros JÁ validados antes da
    existência dessas colunas. Fonte preferida: o JSON exportado na validação
    (models_local/validation/<cat>/<status>/<id>.json, campos original_*). Sem JSON,
    usa os valores atuais do registro (validações que não corrigiram a classe).
    Idempotente: só toca registros validados com pred_category vazio.
    """
    import glob
    import json
    import os

    base = validation_dir or os.path.join(getattr(settings, "_REPO_ROOT", ""), "models_local", "validation")
    originals = {}
    for path in glob.glob(os.path.join(base, "*", "*", "*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("id"):
                originals[meta["id"]] = meta
        except (OSError, ValueError):
            continue
    updated = 0
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT id, label, category, bbox FROM detections "
            "WHERE is_correct IS NOT NULL AND pred_category IS NULL")).fetchall()
        for rid, label, category, bbox in rows:
            meta = originals.get(rid, {})
            ob = meta.get("original_bbox")
            conn.execute(text(
                "UPDATE detections SET pred_label=:l, pred_category=:c, pred_bbox=:b WHERE id=:i"),
                {"l": meta.get("original_label") or label, "c": meta.get("original_category") or category,
                 "b": json.dumps(ob) if ob is not None else bbox, "i": rid})
            updated += 1
        conn.commit()
    if updated:
        logger.info("Migração: predição original preenchida em %d registros validados.", updated)
    return updated