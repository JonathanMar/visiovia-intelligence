import subprocess
import numpy as np

from core.settings import settings


class FFmpegRTSPStream:

    def __init__(self):

        self.width = 640
        self.height = 360

        self.process = None

        self.start()

    def start(self):

        command = [
            "ffmpeg",
            "-rtsp_transport",
            "tcp",

            "-i",
            settings.RTSP_URL,

            "-vf",
            f"fps={settings.TARGET_FPS},scale={self.width}:{self.height}",

            "-f",
            "rawvideo",

            "-pix_fmt",
            "bgr24",

            "-"
        ]

        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10**8
        )

    def read(self):

        frame_size = self.width * self.height * 3

        raw_frame = self.process.stdout.read(frame_size)

        if len(raw_frame) != frame_size:
            raise RuntimeError("Invalid frame size")

        frame = np.frombuffer(
            raw_frame,
            dtype=np.uint8
        ).reshape(
            (self.height, self.width, 3)
        )

        return frame

    def stop(self):

        if self.process:
            self.process.kill()
