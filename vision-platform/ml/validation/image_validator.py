import os
import time
import glob
import cv2
import numpy as np
from typing import Dict, List, Any, Optional

from ml.validation.metrics_evaluator import MetricsEvaluator

# Cores por categoria (BGR)
CATEGORY_COLORS = {
    "vehicle": (255, 128, 0),      # Azul claro / Laranja
    "motorcycle": (0, 165, 255),   # Laranja
    "person": (0, 255, 0),         # Verde
    "helmet": (255, 0, 0),         # Azul
    "no_helmet": (0, 0, 255),      # Vermelho
    "other": (200, 200, 200)       # Cinza
}

class ImageValidator:
    """
    Validador de imagens para o TCC — VisioVia Intelligence.
    Aplica inferência, desenha anotações visuais e gera estatísticas.
    """

    def __init__(self, detector=None, output_dir: str = "validation_results/images"):
        self.detector = detector
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def draw_annotations(self, frame: np.ndarray, detections: List[Dict[str, Any]], title: str = "") -> np.ndarray:
        """
        Desenha bounding boxes, labels, pontuações de confiança e painel informativo no frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        counts = {}

        for det in detections:
            label = det.get("label", "unknown")
            category = det.get("category", "other")
            conf = det.get("confidence", 0.0)
            bbox = det.get("bbox", [0, 0, 1, 1])

            counts[label] = counts.get(label, 0) + 1

            # Converte bbox normalizada [0-1] para pixels
            x1 = int(bbox[0] * w)
            y1 = int(bbox[1] * h)
            x2 = int(bbox[2] * w)
            y2 = int(bbox[3] * h)

            color = CATEGORY_COLORS.get(category, CATEGORY_COLORS.get(label, (0, 255, 255)))

            # Retângulo da caixa
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label + Confiança
            text = f"{label} {conf*100:.1f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            # Box de fundo para o texto
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(annotated, text, (x1 + 3, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Painel Overlay de Estatísticas
        overlay = annotated.copy()
        cv2.rectangle(overlay, (10, 10), (280, 40 + len(counts) * 20), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)

        cv2.putText(annotated, f"VisioVia — {title or 'Validacao'}", (15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        y_offset = 48
        for lbl, count in counts.items():
            cv2.putText(annotated, f"{lbl.capitalize()}: {count}", (15, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            y_offset += 20

        return annotated

    def validate_image_path(self, image_path: str, ground_truth: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Valida uma única imagem pelo caminho do arquivo.
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Não foi possível ler a imagem: {image_path}")

        filename = os.path.basename(image_path)
        start_t = time.perf_counter()

        if self.detector is not None:
            try:
                detections = self.detector.detect(img)
            except Exception as e:
                detections = []
        else:
            detections = []

        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        # Desenha anotações e salva
        annotated_img = self.draw_annotations(img, detections, title=filename)
        output_path = os.path.join(self.output_dir, f"annotated_{filename}")
        cv2.imwrite(output_path, annotated_img)

        result = {
            "filename": filename,
            "input_path": image_path,
            "output_path": output_path,
            "latency_ms": round(elapsed_ms, 2),
            "total_detections": len(detections),
            "detections": detections,
        }

        if ground_truth:
            eval_metrics = MetricsEvaluator.evaluate_detections(detections, ground_truth)
            result["metrics"] = eval_metrics

        return result

    def validate_directory(self, input_dir: str, ground_truths_map: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
        """
        Valida um diretório completo de imagens (jpg, png, jpeg).
        """
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(input_dir, ext)))
            image_files.extend(glob.glob(os.path.join(input_dir, ext.upper())))

        image_files = sorted(list(set(image_files)))
        
        results = []
        latencies = []
        label_counts = {}
        category_counts = {}

        total_gt = 0
        total_tp = 0
        total_fp = 0
        total_fn = 0

        for img_path in image_files:
            fname = os.path.basename(img_path)
            gt = ground_truths_map.get(fname) if ground_truths_map else None
            
            res = self.validate_image_path(img_path, ground_truth=gt)
            results.append(res)
            latencies.append(res["latency_ms"])

            for det in res["detections"]:
                lbl = det.get("label", "unknown")
                cat = det.get("category", "other")
                label_counts[lbl] = label_counts.get(lbl, 0) + 1
                category_counts[cat] = category_counts.get(cat, 0) + 1

            if "metrics" in res:
                m = res["metrics"]
                total_tp += m["true_positives"]
                total_fp += m["false_positives"]
                total_fn += m["false_negatives"]
                total_gt += m["total_ground_truth"]

        perf = MetricsEvaluator.summarize_performance(latencies)

        overall_metrics = None
        if total_gt > 0 or (total_tp + total_fp) > 0:
            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            acc = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0
            overall_metrics = {
                "true_positives": total_tp,
                "false_positives": total_fp,
                "false_negatives": total_fn,
                "precision_percentage": round(precision * 100, 2),
                "recall_percentage": round(recall * 100, 2),
                "f1_score": round(f1, 4),
                "accuracy_percentage": round(acc * 100, 2)
            }

        return {
            "total_images_processed": len(image_files),
            "label_counts": label_counts,
            "category_counts": category_counts,
            "performance": perf,
            "overall_metrics": overall_metrics,
            "details": results
        }
