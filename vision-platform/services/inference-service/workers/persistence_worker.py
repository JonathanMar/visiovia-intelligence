import time

from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel


def persistence_worker(detection_queue):

    db = SessionLocal()

    while True:

        try:

            item = detection_queue.get()

            detection = DetectionModel(
                label="no_helmet",
                confidence=0.99,
                bbox=[0, 0, 100, 100],
                camera_id="camera-01"
            )

            db.add(detection)

            db.commit()

        except Exception as e:

            print(f"[PERSISTENCE] {e}")

            db.rollback()

            time.sleep(1)
