import select
import shutil
import subprocess
import logging
import numpy as np

from core.settings import settings

logger = logging.getLogger(__name__)

# Timeout de leitura de frame em segundos.
# Se o stream travar sem fechar a conexão, o read() bloquearia para sempre.
_READ_TIMEOUT_S = 5.0


def _is_mock_url(url: str) -> bool:
    """URLs que não devem abrir FFmpeg: dummy/disabled/empty."""
    if not url:
        return True
    u = url.strip().lower()
    return u in {"rtsp://dummy", "disabled", "disabled://", "disabled://no-camera"} or u.startswith("disabled://")


class FFmpegRTSPStream:
    """
    Captura frames de um stream RTSP via FFmpeg em um subprocess.

    A resolução de captura é determinada por settings (STREAM_WIDTH / STREAM_HEIGHT)
    para evitar valores hardcoded e garantir consistência com o pipeline.
    """

    def __init__(self):
        self.width: int = settings.STREAM_WIDTH
        self.height: int = settings.STREAM_HEIGHT
        self.process: subprocess.Popen | None = None
        self.mock: bool = False
        self.start()

    def start(self) -> None:
        url = settings.RTSP_URL
        if _is_mock_url(url):
            logger.info("[RTSP] Modo mock ativado para URL '%s' (sem FFmpeg).", url)
            self.mock = True
            self.process = None
            return

        if shutil.which("ffmpeg") is None:
            logger.warning("[RTSP] FFmpeg não encontrado no PATH. Usando modo mock.")
            self.mock = True
            self.process = None
            return

        command = [
            "ffmpeg",
            "-rtsp_transport", "tcp",
            "-i", url,
            "-vf", f"fps={settings.TARGET_FPS},scale={self.width}:{self.height}",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-",
        ]

        logger.info("[RTSP] Iniciando stream: %s", url)
        try:
            self.process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=10 ** 8,
            )
            self.mock = False
        except FileNotFoundError:
            logger.warning("[RTSP] FFmpeg indisponível. Usando modo mock.")
            self.mock = True
            self.process = None

    def read(self) -> np.ndarray:
        """
        Lê um frame do stream. Lança RuntimeError se o pipe fechar,
        o tamanho do frame for inválido ou o timeout de leitura for atingido.
        """
        if self.mock or self.process is None or self.process.stdout is None:
            import time
            import cv2
            from api.live import _make_synthetic_frame

            time.sleep(1.0 / max(settings.TARGET_FPS, 1))
            idx = int(time.time() * max(settings.TARGET_FPS, 1)) % 1000
            frame = _make_synthetic_frame(idx)
            return cv2.resize(frame, (self.width, self.height))

        frame_size = self.width * self.height * 3

        # Aguarda dados disponíveis no pipe com timeout para evitar bloqueio eterno
        ready, _, _ = select.select([self.process.stdout], [], [], _READ_TIMEOUT_S)
        if not ready:
            raise RuntimeError(
                f"[RTSP] Timeout de {_READ_TIMEOUT_S}s aguardando frame do stream."
            )

        raw_frame = self.process.stdout.read(frame_size)

        if len(raw_frame) != frame_size:
            raise RuntimeError(
                f"[RTSP] Frame inválido: esperado {frame_size} bytes, "
                f"recebido {len(raw_frame)}. Stream encerrado?"
            )

        return np.frombuffer(raw_frame, dtype=np.uint8).reshape(
            (self.height, self.width, 3)
        )

    def stop(self) -> None:
        """Encerra o subprocess FFmpeg graciosamente."""
        if self.process is None:
            return

        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("[RTSP] FFmpeg não encerrou no prazo — forçando kill.")
            self.process.kill()
            self.process.wait()
        finally:
            self.process = None
