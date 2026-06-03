import time
import logging

from infrastructure.rtsp.ffmpeg_stream import FFmpegRTSPStream

logger = logging.getLogger(__name__)


def capture_worker(frame_queue):
    """
    Processo de captura: lê frames continuamente do stream RTSP via FFmpeg
    e os coloca na frame_queue. Descarta frames antigos quando a fila está cheia
    para garantir que o inference_worker sempre processe frames recentes.
    """
    stream = FFmpegRTSPStream()

    while True:
        try:
            frame = stream.read()

            # Descarta frame antigo se a fila estiver cheia (mantém latência baixa)
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except Exception:
                    pass

            frame_queue.put_nowait(frame)

        except Exception as e:
            logger.error("[CAPTURE] Erro ao capturar frame: %s", e)
            logger.info("[CAPTURE] Tentando reconectar em 2s...")
            time.sleep(2)

            # Tenta reiniciar o stream após falha
            try:
                stream.stop()
                stream.start()
            except Exception as restart_error:
                logger.error("[CAPTURE] Falha ao reiniciar stream: %s", restart_error)
