import time
import gc

from infrastructure.detectors.onnx_detector import ONNXDetector


def inference_worker(frame_queue, detection_queue):

    detector = ONNXDetector()

    while True:

        try:

            frame = frame_queue.get()

            start = time.time()

            results = detector.predict(frame)

            latency = (time.time() - start) * 1000

            payload = {
                "results": str(results),
                "latency_ms": latency,
                "timestamp": time.time()
            }

            if detection_queue.full():

                try:
                    detection_queue.get_nowait()
                except:
                    pass

            detection_queue.put_nowait(payload)

            del frame
            del results

            gc.collect()

        except Exception as e:

            print(f"[INFERENCE] {e}")

            time.sleep(1)
