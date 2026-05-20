import multiprocessing as mp

from fastapi import FastAPI

from infrastructure.database.database import (
    Base,
    engine,
    enable_sqlite_wal
)

from api.health import router as health_router

from workers.capture_worker import capture_worker
from workers.inference_worker import inference_worker
from workers.persistence_worker import persistence_worker

app = FastAPI()

app.include_router(health_router)

Base.metadata.create_all(bind=engine)

enable_sqlite_wal()

frame_queue = mp.Queue(maxsize=1)

detection_queue = mp.Queue(maxsize=100)

capture_process = mp.Process(
    target=capture_worker,
    args=(frame_queue,)
)

inference_process = mp.Process(
    target=inference_worker,
    args=(frame_queue, detection_queue)
)

persistence_process = mp.Process(
    target=persistence_worker,
    args=(detection_queue,)
)

capture_process.start()

inference_process.start()

persistence_process.start()
