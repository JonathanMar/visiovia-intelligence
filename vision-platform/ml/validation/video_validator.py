import os
import time
import cv2
import numpy as np
from typing import Dict, List, Any, Optional

from ml.validation.metrics_evaluator import MetricsEvaluator
from ml.validation.image_validator import ImageValidator

class VideoValidator:
    """
    Validador de vídeo para o TCC — VisioVia Intelligence.
    Processa arquivos de vídeo frame a frame, gera anotações visuais em vídeo gravado (MP4),
    calcula o FPS real de inferência e contabiliza tráfego de veículos e pedestres.
    """

    def __init__(self, detector=None, output_dir: str = "validation_results/videos"):
        self.detector = detector
        self.output_dir = output_dir
        self.image_validator = ImageValidator(detector=detector, output_dir=output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

    def validate_video(
        self,
        video_path: str,
        output_filename: Optional[str] = None,
        max_frames: Optional[int] = None,
        target_fps: float = 30.0
    ) -> Dict[str, Any]:
        """
        Processa um arquivo de vídeo (MP4/AVI), renderiza caixas delimitadoras e estatísticas
        e gera o arquivo de vídeo anotado.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Não foi possível abrir o vídeo: {video_path}")

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or target_fps
        total_frames_in_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not output_filename:
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_filename = f"annotated_{base_name}.mp4"

        output_path = os.path.join(self.output_dir, output_filename)

        # VideoWriter com codec mp4v / avc1
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(output_path, fourcc, fps_in, (orig_w, orig_h))

        frame_count = 0
        latencies_ms = []
        total_detections_count = 0
        label_counts = {}
        category_counts = {}

        start_total_t = time.perf_counter()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if max_frames and frame_count > max_frames:
                break

            t0 = time.perf_counter()
            if self.detector is not None:
                try:
                    detections = self.detector.detect(frame)
                except Exception as e:
                    detections = []
            else:
                detections = []

            infer_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(infer_ms)

            total_detections_count += len(detections)

            for det in detections:
                lbl = det.get("label", "unknown")
                cat = det.get("category", "other")
                label_counts[lbl] = label_counts.get(lbl, 0) + 1
                category_counts[cat] = category_counts.get(cat, 0) + 1

            # Desenha anotações no frame
            annotated_frame = self.image_validator.draw_annotations(
                frame,
                detections,
                title=f"TCC Video — Frame {frame_count}/{total_frames_in_file if total_frames_in_file > 0 else '?'}"
            )

            # Adiciona indicador de FPS no canto inferior direito
            current_fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0
            fps_text = f"Infer: {infer_ms:.1f}ms | FPS: {current_fps:.1f}"
            cv2.putText(annotated_frame, fps_text, (orig_w - 280, orig_h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

            out_writer.write(annotated_frame)

        cap.release()
        out_writer.release()

        total_elapsed_sec = time.perf_counter() - start_total_t
        perf_summary = MetricsEvaluator.summarize_performance(latencies_ms)
        perf_summary["real_pipeline_fps"] = round(frame_count / total_elapsed_sec, 2) if total_elapsed_sec > 0 else 0.0

        return {
            "video_input": video_path,
            "video_output": output_path,
            "resolution": f"{orig_w}x{orig_h}",
            "frames_processed": frame_count,
            "total_elapsed_seconds": round(total_elapsed_sec, 2),
            "performance": perf_summary,
            "total_detections": total_detections_count,
            "label_counts": label_counts,
            "category_counts": category_counts
        }
