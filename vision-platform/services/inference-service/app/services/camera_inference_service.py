import time
import logging

from app.services.camera_stream import CameraStream
from app.domain.rules import detect_non_compliance
from app.infra.database import SessionLocal
from app.repositories.detection_repository import DetectionRepository

logger = logging.getLogger(__name__)

BATCH_SIZE = 50


class CameraInferenceService:

    def __init__(
        self,
        detector,
        rtsp_url: str,
        camera_id: str
    ):
        self.detector = detector
        self.rtsp_url = rtsp_url
        self.camera_id = camera_id

        self.camera = CameraStream(rtsp_url)

        self.running = False

    def start(self):

        logger.info(f"[CAMERA] Starting: {self.camera_id}")

        self.running = True

        db = SessionLocal()  # ✅ sessão própria da thread
        repo = DetectionRepository(db)

        buffer = []
        frame_count = 0

        try:
            while self.running:
                try:
                    frame = self.camera.read()
                    frame_count += 1

                    # reduz carga
                    if frame_count % 5 != 0:
                        continue

                    results = self.detector.predict(frame)
                    detections = detect_non_compliance(results)

                    if detections:
                        buffer.extend(detections)

                    # batch insert
                    if len(buffer) >= BATCH_SIZE:
                        repo.save_many(buffer, camera_id=self.camera_id)
                        buffer.clear()

                    time.sleep(0.05)  # controle de taxa (~20 FPS)

                except Exception as e:
                    logger.exception(f"[CAMERA] Processing error: {e}")
                    time.sleep(2)

        finally:
            if buffer:
                repo.save_many(buffer, camera_id=self.camera_id)

            db.close()
            self.camera.release()

            logger.info(f"[CAMERA] Stopped: {self.camera_id}")

    def stop(self):
        self.running = False