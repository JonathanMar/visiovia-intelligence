import multiprocessing as mp
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from infrastructure.database.database import (
    Base, engine, enable_sqlite_wal, migrate_database
)
from api.health import router as health_router
from api.auth import router as auth_router
from core.security_headers import SecurityHeadersMiddleware
from core.auth_middleware import AuthMiddleware
from core.body_limit import BodyLimitMiddleware
from api.stats import router as stats_router
from api.model_metrics import router as model_metrics_router
from api.reporting import router as reporting_router
from api.batch import router as batch_router
from api.test_sets import router as test_sets_router
from api.live import router as live_router
from api.upload import router as upload_router
from api.campus import router as campus_router
from api.demo import router as demo_router
from workers.capture_worker import capture_worker
from workers.primary_worker import primary_worker
from workers.helmet_worker import helmet_worker
from workers.seatbelt_worker import seatbelt_worker
from workers.persistence_worker import persistence_worker
from core.logging import setup_logging
from core.settings import settings

logger = setup_logging()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Gerencia ciclo de vida: DB → workers → shutdown limpo."""

    # ── Banco de dados ──
    Base.metadata.create_all(bind=engine)
    enable_sqlite_wal()
    migrate_database()

    # ── Diretório de frames ──
    os.makedirs(settings.FRAMES_DIR, exist_ok=True)

    # ── Nome do túnel para o stream ao vivo direto (consulta em thread, não atrasa o início) ──
    from core import stream_ticket
    stream_ticket._tailnet_host()
    logger.info(f"Frames serão salvos em: {settings.FRAMES_DIR}")

    # ── Modelos extras (models_local/plugins.json): carrega em thread para os erros saírem no log já no início ──
    import threading
    from infrastructure.detectors.plugins import get_plugins
    threading.Thread(target=get_plugins, name="plugins-load", daemon=True).start()

    processes: list[mp.Process] = []

    if not settings.ENABLE_BACKGROUND_PIPELINE:
        logger.warning(
            "ENABLE_BACKGROUND_PIPELINE=false: modo dashboard-only, "
            "nenhum worker de captura/inferência será iniciado."
        )
        yield
        return

    # ── Filas de comunicação ──
    frame_queue     = mp.Queue(maxsize=settings.MAX_QUEUE_SIZE)
    moto_queue      = mp.Queue(maxsize=settings.MOTO_QUEUE_SIZE)
    vehicle_queue   = mp.Queue(maxsize=settings.SEATBELT_QUEUE_SIZE)
    detection_queue = mp.Queue(maxsize=settings.DETECTION_QUEUE_SIZE)

    # ── Processos ──
    processes = [
        mp.Process(target=capture_worker,     args=(frame_queue,),                                   name="capture",     daemon=True),
        mp.Process(target=primary_worker,     args=(frame_queue, moto_queue, detection_queue, vehicle_queue), name="primary", daemon=True),
        mp.Process(target=helmet_worker,      args=(moto_queue, detection_queue),                     name="helmet",      daemon=True),
        mp.Process(target=seatbelt_worker,    args=(vehicle_queue, detection_queue),                   name="seatbelt",    daemon=True),
        mp.Process(target=persistence_worker, args=(detection_queue,),                                name="persistence", daemon=True),
    ]

    for p in processes:
        p.start()
        logger.info(f"Processo '{p.name}' iniciado (PID {p.pid})")

    yield  # API disponível

    # ── Shutdown ──
    logger.info("Encerrando pipeline...")
    for p in processes:
        p.terminate()
        p.join(timeout=5)
        if p.is_alive():
            p.kill()
        logger.info(f"Processo '{p.name}' encerrado.")


app = FastAPI(
    title="VisioVia Inference Service",
    description="Monitoramento de tráfego em tempo real via visão computacional.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(AuthMiddleware)
app.add_middleware(BodyLimitMiddleware)       # antes do login: corpo grande é recusado sem ler
app.add_middleware(SecurityHeadersMiddleware)   # externo: vale também para as respostas do login   # login obrigatório (AUTH_ENABLED); ver docs/AUTENTICACAO.md

app.include_router(health_router)
app.include_router(auth_router)
app.include_router(stats_router)
app.include_router(model_metrics_router)
app.include_router(reporting_router)
app.include_router(batch_router)
app.include_router(test_sets_router)
app.include_router(live_router)
app.include_router(upload_router)
app.include_router(campus_router)
app.include_router(demo_router)

# Serve arquivos estáticos (CSS, JS, imagens futuras)
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def dashboard():
    """Serve o dashboard principal."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/login", include_in_schema=False)
async def login_page():
    """Tela de login, primeiro acesso (criar administrador) e troca de senha provisória."""
    return FileResponse(os.path.join(STATIC_DIR, "login.html"), headers={"Cache-Control": "no-store"})


@app.get("/teste", include_in_schema=False)
async def test_page():
    """Página de teste: câmeras públicas e envio de imagens (visitantes e equipe)."""
    return FileResponse(os.path.join(STATIC_DIR, "teste.html"), headers={"Cache-Control": "no-store"})
