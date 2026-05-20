from pathlib import Path
import time
import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session

from app.services.inference_service import InferenceService
from app.infra.database import SessionLocal, engine, Base
from app.repositories.detection_repository import DetectionRepository
from app.infra.detectors.yolo_detector import YOLODetector
from shared.schemas.prediction_response import PredictionResponse

from threading import Thread

from app.services.camera_inference_service import (
    CameraInferenceService
)

from app.services.camera_stream import CameraStream

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

Base.metadata.create_all(bind=engine)

app = FastAPI()

camera_worker = None
camera_thread = None

BASE_DIR = Path(__file__).resolve()

ROOT_DIR = BASE_DIR.parent.parent.parent.parent

MODEL_PATH = ROOT_DIR / "ml" / "models" / "helmet" / "weights" / "best.pt"

detector = YOLODetector(str(MODEL_PATH))

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_inference_service(db: Session = Depends(get_db)):
    repo = DetectionRepository(db)
    return InferenceService(detector, repo)

@app.get("/camera/test")
def test_camera():

    rtsp_url = (
        "rtsp://admin:123456789abc@"
        "192.168.0.121:554/"
        "cam/realmonitor?channel=1&subtype=1"
    )

    camera = CameraStream(rtsp_url)

    frame = camera.read()

    shape = frame.shape

    camera.release()

    return {
        "status": "connected",
        "shape": shape
    }

@app.get("/camera/predict")
def predict_camera():

    rtsp_url = (
        "rtsp://admin:123456789abc@"
        "192.168.0.121:554/"
        "cam/realmonitor?channel=1&subtype=1"
    )

    camera = CameraStream(rtsp_url)

    frame_count = 0

    while True:

        frame = camera.read()

        frame_count += 1

        if frame_count % 5 != 0:
            continue

        detections = detector.predict(frame)

        print(detections)

        break

    camera.release()

    return {
        "status": "processed"
    }

@app.post("/camera/start")
def start_camera():

    global camera_worker
    global camera_thread

    if camera_worker:
        return {"status": "already_running"}

    rtsp_url = (
        "rtsp://admin:123456789abc@"
        "192.168.0.121:554/"
        "cam/realmonitor?channel=1&subtype=1"
    )

    camera_worker = CameraInferenceService(
        detector=detector,
        rtsp_url=rtsp_url,
        camera_id="camera-01"
    )

    camera_thread = Thread(
        target=camera_worker.start,
        daemon=True
    )

    camera_thread.start()

    return {"status": "started"}

@app.post("/camera/stop")
def stop_camera():

    global camera_worker

    if not camera_worker:

        return {
            "status": "not_running"
        }

    camera_worker.stop()

    camera_worker = None

    return {
        "status": "stopped"
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    service: InferenceService = Depends(get_inference_service)
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are allowed")

    start = time.time()

    contents = await file.read()
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    try:
        detections = service.run(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency = (time.time() - start) * 1000

    return PredictionResponse(
        detections=detections,
        count=len(detections),
        alert=len(detections) > 0,
        latency_ms=latency
    )