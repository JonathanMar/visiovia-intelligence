import os
import time
import glob
import cv2
import numpy as np
from typing import Dict, List, Any, Optional

from ml.validation.metrics_evaluator import MetricsEvaluator

# Cores por categoria (BGR)
CATEGORY_COLORS = {
    "vehicle":    (0, 165, 255),   # Laranja
    "motorcycle": (0, 140, 255),   # Laranja mais claro
    "person":     (0, 255, 0),     # Verde
    "helmet":     (255, 0, 0),     # Azul
    "no_helmet":  (0, 0, 255),     # Vermelho
    "other":      (200, 200, 200)  # Cinza
}

# Cores para status de validação (BGR)
GT_COLOR      = (0, 255, 0)      # Verde  — ground truth
TP_COLOR      = (0, 255, 0)      # Verde  — detecção correta (True Positive)
FP_COLOR      = (0, 0, 255)      # Vermelho — falso positivo
FN_COLOR      = (0, 165, 255)    # Laranja — falso negativo (GT não detectado)
IOU_THRESHOLD = 0.5


def _draw_dashed_rect(img: np.ndarray, pt1: tuple, pt2: tuple, color: tuple, thickness: int = 2, dash_len: int = 8, gap: int = 6) -> None:
    """Desenha um retângulo tracejado para distinguir ground truth de detecções."""
    x1, y1 = pt1
    x2, y2 = pt2
    for x, y, w, h in [
        (x1, y1, x2 - x1, 2),
        (x1, y2 - 2, x2 - x1, 2),
        (x1, y1, 2, y2 - y1),
        (x2 - 2, y1, 2, y2 - y1),
    ]:
        for i in range(0, max(w, h), dash_len + gap):
            if h <= 2:
                s = (x + i, y)
                e = (min(x + i + dash_len, x + w), y)
            else:
                s = (x, y + i)
                e = (x, min(y + i + dash_len, y + h))
            cv2.line(img, s, e, color, thickness)


class ImageValidator:
    """
    Validador de imagens para o TCC — VisioVia Intelligence.
    Aplica inferência, desenha anotações visuais e gera estatísticas.
    """

    def __init__(self, detector=None, output_dir: str = "validation_results/images"):
        self.detector = detector
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def draw_annotations(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        title: str = "",
        ground_truth: Optional[List[Dict[str, Any]]] = None,
    ) -> np.ndarray:
        """
        Desenha bounding boxes, labels, pontuações de confiança e painel informativo no frame.

        Quando *ground_truth* é fornecido, a imagem é enriquecida para validação visual:
          - Ground truth: caixas verdes tracejadas.
          - Detecção correta (TP): caixa verde sólida.
          - Falso positivo (FP): caixa vermelha sólida.
          - Falso negativo (FN): caixa laranja tracejada (GT não detectado).
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        counts = {}

        # ── Match predições ↔ ground truth (IoU) ──────────────────────────
        match_status: Dict[int, str] = {}   # det_idx → "tp" | "fp"
        matched_gt: List[bool] = [False] * (len(ground_truth) if ground_truth else 0)

        if ground_truth:
            sorted_det_indices = sorted(
                range(len(detections)),
                key=lambda i: detections[i].get("confidence", 0.0),
                reverse=True,
            )
            for det_idx in sorted_det_indices:
                det = detections[det_idx]
                p_label = det.get("label", "unknown")
                p_box = det.get("bbox", [0, 0, 1, 1])

                best_iou = 0.0
                best_gt_idx = -1
                for gt_idx, gt in enumerate(ground_truth):
                    if matched_gt[gt_idx]:
                        continue
                    if gt.get("label") != p_label:
                        continue
                    iou = MetricsEvaluator.calculate_iou(p_box, gt.get("bbox", [0, 0, 1, 1]))
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx

                if best_iou >= IOU_THRESHOLD and best_gt_idx >= 0:
                    match_status[det_idx] = "tp"
                    matched_gt[best_gt_idx] = True
                else:
                    match_status[det_idx] = "fp"

        # ── Desenha ground truth (caixas verdes tracejadas / laranja FN) ──
        if ground_truth:
            for gt_idx, gt in enumerate(ground_truth):
                label = gt.get("label", "unknown")
                bbox = gt.get("bbox", [0, 0, 1, 1])
                x1 = int(bbox[0] * w)
                y1 = int(bbox[1] * h)
                x2 = int(bbox[2] * w)
                y2 = int(bbox[3] * h)

                is_fn = not matched_gt[gt_idx]
                gt_color = FN_COLOR if is_fn else GT_COLOR

                _draw_dashed_rect(annotated, (x1, y1), (x2, y2), gt_color, 2)
                gt_text = f"GT:{label}{' (FN)' if is_fn else ''}"
                (tw, th), _ = cv2.getTextSize(gt_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(annotated, (x1, max(0, y1 - th - 4)), (x1 + tw + 4, y1), (0, 0, 0), -1)
                cv2.putText(annotated, gt_text, (x1 + 2, max(10, y1 - 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, gt_color, 1, cv2.LINE_AA)

        # ── Desenha detecções ───────────────────────────────────────────────
        for det_idx, det in enumerate(detections):
            label = det.get("label", "unknown")
            category = det.get("category", "other")
            conf = det.get("confidence", 0.0)
            bbox = det.get("bbox", [0, 0, 1, 1])

            counts[label] = counts.get(label, 0) + 1

            x1 = int(bbox[0] * w)
            y1 = int(bbox[1] * h)
            x2 = int(bbox[2] * w)
            y2 = int(bbox[3] * h)

            status = match_status.get(det_idx)
            if status == "tp":
                color = TP_COLOR
            elif status == "fp":
                color = FP_COLOR
            else:
                color = CATEGORY_COLORS.get(category, CATEGORY_COLORS.get(label, (0, 255, 255)))

            # Caixa da detecção
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label + Confiança + status
            status_tag = f"{'✓' if status == 'tp' else '✗' if status == 'fp' else ''}".strip()
            prefix = f"{status}{' ' if status_tag else ''}" if status in ("tp", "fp") else ""
            text = f"{prefix}{label} {conf*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(annotated, text, (x1 + 3, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Painel Overlay de Estatísticas ─────────────────────────────────
        overlay = annotated.copy()
        panel_h = 40 + max(len(counts), 1) * 20
        cv2.rectangle(overlay, (10, 10), (280, panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)

        cv2.putText(annotated, f"VisioVia — {title or 'Validacao'}", (15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        y_offset = 48
        for lbl, count in counts.items():
            cv2.putText(annotated, f"{lbl.capitalize()}: {count}", (15, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            y_offset += 20

        # ── Legenda de cores (só quando há ground truth) ───────────────────
        if ground_truth:
            legend_y = panel_h + 20
            cv2.putText(annotated, f"Legenda: GT={gt_color_label(GT_COLOR)} | TP={gt_color_label(TP_COLOR)} | FP={gt_color_label(FP_COLOR)} | FN={gt_color_label(FN_COLOR)}",
                        (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)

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

        # Desenha anotações (inclui ground truth quando disponível) e salva
        annotated_img = self.draw_annotations(img, detections, title=filename, ground_truth=ground_truth)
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


def gt_color_label(color: tuple) -> str:
    """Helper: retorna o nome da cor para a legenda textual."""
    names = {
        (0, 255, 0):     "VERDE",
        (0, 0, 255):     "VERMELHO",
        (0, 165, 255):   "LARANJA",
    }
    return names.get(color, "COR")
