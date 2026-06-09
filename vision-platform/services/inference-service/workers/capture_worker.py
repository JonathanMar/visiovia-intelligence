import logging

from core.retry import ExponentialBackoff
from infrastructure.rtsp.ffmpeg_stream import FFmpegRTSPStream

logger = logging.getLogger(__name__)


def capture_worker(frame_queue):
    """
    Processo de captura — Etapa 0 do pipeline.

    Lê frames continuamente do stream RTSP via FFmpeg e os coloca na
    frame_queue. Descarta frames antigos quando a fila está cheia para
    garantir que os workers downstream sempre processem frames recentes.

    Reconecta automaticamente em caso de falha com backoff exponencial
    (intervalo máximo de 60s) para não sobrecarregar a câmera/rede.
    """
    backoff = ExponentialBackoff(base=1.0, cap=60.0, logger=logger, context="CAPTURE")
    stream = FFmpegRTSPStream()

    while True:
        try:
            frame = stream.read()
            backoff.reset()

            # Descarta frame antigo se a fila estiver cheia (mantém latência baixa)
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except Exception:
                    pass

            frame_queue.put_nowait(frame)

        except Exception as e:
            backoff.wait(e)

            # Tenta reiniciar o stream após falha
            try:
                stream.stop()
                stream = FFmpegRTSPStream()
            except Exception as restart_error:
                logger.error("[CAPTURE] Falha ao reiniciar stream: %s", restart_error)
