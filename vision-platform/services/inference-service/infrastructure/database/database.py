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
    """Ativa WAL mode para melhor concorrência entre leituras e escritas."""
    @event.listens_for(engine, "connect")
    def _set_wal_mode(dbapi_connection, _):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA cache_size=-32000")  # 32MB cache
        cursor.close()


def migrate_database():
    """
    Aplica migrações incrementais via ALTER TABLE.
    Seguro de rodar múltiplas vezes — só adiciona colunas ausentes.
    """
    # Novas colunas na tabela 'detections'
    new_columns = {
        "frame_path":   "ALTER TABLE detections ADD COLUMN frame_path TEXT",
        "category":     "ALTER TABLE detections ADD COLUMN category TEXT",
        "source_model": "ALTER TABLE detections ADD COLUMN source_model TEXT",
    }
    try:
        with engine.connect() as conn:
            # Migrações na tabela detections
            rows = conn.execute(text("PRAGMA table_info(detections)")).fetchall()
            existing = {row[1] for row in rows}
            for col, sql in new_columns.items():
                if col not in existing:
                    conn.execute(text(sql))
                    logger.info("Migração: coluna '%s' adicionada em detections.", col)
            conn.commit()
    except Exception as e:
        logger.warning("migrate_database (detections): %s", e)