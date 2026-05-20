import time

from infrastructure.rtsp.ffmpeg_stream import FFmpegRTSPStream


def capture_worker(frame_queue):

    stream = FFmpegRTSPStream()

    while True:

        try:

            frame = stream.read()

            if frame_queue.full():

                try:
                    frame_queue.get_nowait()
                except:
                    pass

            frame_queue.put_nowait(frame)

        except Exception as e:

            print(f"[CAPTURE] {e}")

            time.sleep(2)
