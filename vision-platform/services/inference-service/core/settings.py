from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    APP_NAME: str = "visiovia-edge"

    # --- Câmera ---
    RTSP_URL: str = Field(...)
    CAMERA_ID: str = "camera-01"

    # Resolução de captura do stream RTSP (entrada do pipeline, antes do resize do modelo)
    STREAM_WIDTH: int = 640
    STREAM_HEIGHT: int = 360

    # --- Modelo Capacete (ONNX customizado) ---
    MODEL_PATH: str = "/models/helmet.onnx"
    INPUT_WIDTH: int = 416
    INPUT_HEIGHT: int = 416
    CONFIDENCE_THRESHOLD: float = 0.5

    # --- Modelo Cinto de Segurança (ONNX customizado) ---
    SEATBELT_MODEL_PATH: str = "/models/seatbelt.onnx"
    SEATBELT_INPUT_WIDTH: int = 640
    SEATBELT_INPUT_HEIGHT: int = 640
    SEATBELT_QUEUE_SIZE: int = 4


    # --- Modelo Geral (YOLOv8n COCO) ---
    COCO_MODEL_PATH: str = "/models/yolov8n.onnx"
    COCO_INPUT_WIDTH: int = 640
    COCO_INPUT_HEIGHT: int = 640
    COCO_CONFIDENCE_THRESHOLD: float = 0.25

    # --- Pipeline ---
    TARGET_FPS: int = 5
    FRAME_SKIP: int = 2          # processa 1 a cada N frames
    MAX_QUEUE_SIZE: int = 2      # frame_queue (sempre frames frescos)
    MOTO_QUEUE_SIZE: int = 4     # moto_queue
    DETECTION_QUEUE_SIZE: int = 200

    # --- Armazenamento de frames ---
    SQLITE_PATH: str = "/data/visiovia.db"
    FRAMES_DIR: str = "/data/frames"
    SAVE_FRAMES: bool = True
    FRAME_JPEG_QUALITY: int = 80  # 0-100

    # --- Classes COCO relevantes ---
    PERSON_CLASS: int = 0
    MOTORCYCLE_CLASS: int = 3
    # bicycle=1, car=2, motorcycle=3, bus=5, truck=7
    VEHICLE_CLASSES: list[int] = [1, 2, 3, 5, 7]

    # --- Logging ---
    LOG_LEVEL: str = "INFO"
    ENABLE_DEBUG: bool = False

    class Config:
        env_file = ".env"


settings = Settings()