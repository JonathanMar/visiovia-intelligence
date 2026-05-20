import cv2
import time
import logging

logger = logging.getLogger(__name__)


class CameraStream:

    def __init__(self, rtsp_url: str):

        self.rtsp_url = rtsp_url

        self.cap = None

        self.connect()

    def connect(self):

        if self.cap:
            self.cap.release()

        logger.info(
            f"Connecting to camera: {self.rtsp_url}"
        )

        self.cap = cv2.VideoCapture(
            self.rtsp_url,
            cv2.CAP_FFMPEG
        )

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():

            raise RuntimeError(
                f"Cannot connect to camera: {self.rtsp_url}"
            )

    def read(self):

        success, frame = self.cap.read()

        if not success:

            logger.warning(
                "Failed to read frame. Reconnecting..."
            )

            self.reconnect()

            success, frame = self.cap.read()

            if not success:
                raise RuntimeError(
                    "Cannot read frame after reconnect"
                )

        return frame

    def reconnect(self):

        self.release()

        time.sleep(2)

        self.connect()

    def release(self):

        if self.cap:
            self.cap.release()