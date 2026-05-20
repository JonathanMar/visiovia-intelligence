from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    APP_NAME: str = "visiovia-edge"

    RTSP_URL: str = Field(...)

    CAMERA_ID: str = "camera-01"

    MODEL_PATH: str = "/models/yolov8n_int8.onnx"

    INPUT_WIDTH: int = 416
    INPUT_HEIGHT: int = 416

    CONFIDENCE_THRESHOLD: float = 0.5

    MAX_QUEUE_SIZE: int = 1

    FRAME_SKIP: int = 2

    TARGET_FPS: int = 5

    SQLITE_PATH: str = "/data/visiovia.db"

    LOG_LEVEL: str = "INFO"

    ENABLE_DEBUG: bool = False

    class Config:
        env_file = ".env"


settings = Settings()