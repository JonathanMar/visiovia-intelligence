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
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA cache_size=-64000")   # 64MB RAM cache
        cursor.execute("PRAGMA temp_store=MEMORY")    # Temp tables na memória
        cursor.execute("PRAGMA mmap_size=268435456")  # 256MB MMAP I/O
        cursor.execute("PRAGMA busy_timeout=5000")    # Timeout de 5s para lock contention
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
    except Exception as e:
        logger.warning("migrate_database: %s", e)