import numpy as np
from typing import Dict, List, Any, Tuple

class MetricsEvaluator:
    """
    Avaliador de métricas de acerto (Precisão, Revogação, F1, IoU, mAP, Latência e FPS)
    para validação experimental de TCC.
    """

    @staticmethod
    def calculate_iou(boxA: List[float], boxB: List[float]) -> float:
        """
        Calcula Intersection over Union (IoU) entre duas Bounding Boxes no formato [x1, y1, x2, y2].
        """
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return float(iou)

    @classmethod
    def evaluate_detections(
        cls,
        predictions: List[Dict[str, Any]],
        ground_truths: List[Dict[str, Any]],
        iou_threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Compara predições com ground truth e retorna matriz de confusão e métricas.
        
        predictions: lista de dicts com 'label', 'bbox' [x1, y1, x2, y2], 'confidence'
        ground_truths: lista de dicts com 'label', 'bbox' [x1, y1, x2, y2]
        """
        tp = 0
        fp = 0
        fn = 0
        
        gt_matched = [False] * len(ground_truths)

        # Ordenar predições por confiança decrescente
        sorted_preds = sorted(predictions, key=lambda x: x.get("confidence", 1.0), reverse=True)

        for pred in sorted_preds:
            p_label = pred["label"]
            p_box = pred["bbox"]

            best_iou = 0.0
            best_gt_idx = -1

            for idx, gt in enumerate(ground_truths):
                if gt_matched[idx]:
                    continue
                if gt["label"] != p_label:
                    continue

                iou = cls.calculate_iou(p_box, gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                tp += 1
                gt_matched[best_gt_idx] = True
            else:
                fp += 1

        fn = sum(1 for matched in gt_matched if not matched)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = (tp) / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

        return {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "total_ground_truth": len(ground_truths),
            "total_predictions": len(predictions),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
            "accuracy_percentage": round(accuracy * 100, 2),
            "precision_percentage": round(precision * 100, 2),
            "recall_percentage": round(recall * 100, 2)
        }

    @staticmethod
    def summarize_performance(latencies_ms: List[float]) -> Dict[str, float]:
        """
        Gera métricas de desempenho temporal (latência e FPS).
        """
        if not latencies_ms:
            return {"avg_latency_ms": 0.0, "fps": 0.0, "p95_latency_ms": 0.0, "p99_latency_ms": 0.0}

        avg_lat = float(np.mean(latencies_ms))
        std_lat = float(np.std(latencies_ms))
        min_lat = float(np.min(latencies_ms))
        max_lat = float(np.max(latencies_ms))
        p95_lat = float(np.percentile(latencies_ms, 95))
        p99_lat = float(np.percentile(latencies_ms, 99))
        fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0

        return {
            "avg_latency_ms": round(avg_lat, 2),
            "std_latency_ms": round(std_lat, 2),
            "min_latency_ms": round(min_lat, 2),
            "max_latency_ms": round(max_lat, 2),
            "p95_latency_ms": round(p95_lat, 2),
            "p99_latency_ms": round(p99_lat, 2),
            "fps": round(fps, 2)
        }
