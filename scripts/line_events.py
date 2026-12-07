"""
line_events.py — Eventos de circulação (cruzamento de linha virtual + sentido) em um vídeo.

Reutiliza o detector COCO e o CentroidTracker do serviço, sem alterá-los, e aplica
domain/line_crossing.py. Saída: CSV de eventos e um resumo JSON.

Os eventos descrevem circulação (classe, ID, sentido, instante). Eles não indicam infração.

Exemplo (linha horizontal na altura y=430 de um vídeo 1280x720):
    python scripts/line_events.py "videos_local/A001_...C003.mov" \
        --line portaria 0 430 1280 430 --labels descendo subindo

Coordenadas em pixels do vídeo ORIGINAL (o script ajusta à resolução processada).

Câmera em movimento: por padrão, frames instáveis não geram eventos (CameraMotionGuard).
Se mais de --max-unstable dos frames estiverem instáveis, o vídeo é marcado como
"inadequado para linha estática" e os eventos devem ser descartados na análise.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "vision-platform" / "services" / "inference-service"))
os.environ.setdefault("RTSP_URL", "disabled://offline")
os.environ.setdefault("COCO_MODEL_PATH", str(REPO / "models_local" / "yolov8n.onnx"))

import cv2  # noqa: E402

from api.live import CentroidTracker  # noqa: E402  (reutilizado, não modificado)
from domain.line_crossing import (  # noqa: E402
    CameraMotionGuard, LineCrossingDetector, VirtualLine, image_direction_labels,
)
from infrastructure.detectors.coco_detector import COCODetector  # noqa: E402

VEHICLES = ("car", "motorcycle", "bus", "truck", "bicycle")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--line", nargs=5, action="append", required=True, metavar=("NOME", "X1", "Y1", "X2", "Y2"),
                    help="linha virtual em pixels do vídeo original (pode repetir)")
    ap.add_argument("--labels", nargs=2, default=None, metavar=("NEG_POS", "POS_NEG"),
                    help="nomes dos sentidos; padrão: pela imagem (descendo/subindo ou para a direita/esquerda)")
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--no-motion-guard", action="store_true", help="NÃO use com câmera na mão")
    ap.add_argument("--max-unstable", type=float, default=0.30)
    ap.add_argument("--out", default=None, help="pasta de saída (padrão: ao lado do vídeo)")
    args = ap.parse_args()

    video = Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"não abre: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, args.max_width / W0)

    lines = []
    for n, x1, y1, x2, y2 in args.line:
        p1, p2 = (float(x1) * scale, float(y1) * scale), (float(x2) * scale, float(y2) * scale)
        labels = tuple(args.labels) if args.labels else image_direction_labels(p1, p2)
        lines.append(VirtualLine(n, p1, p2, direction_labels=labels))
    detector = COCODetector()
    if detector.session is None:
        sys.exit("modelo COCO não encontrado (models_local/yolov8n.onnx)")
    tracker = CentroidTracker(max_disappeared=15, max_distance=90)
    crossing = LineCrossingDetector(lines, classes=VEHICLES)
    guard = None if args.no_motion_guard else CameraMotionGuard()

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if scale < 1.0:
            frame = cv2.resize(frame, (int(W0 * scale), int(H0 * scale)))
        dets = tracker.update(detector.detect(frame), frame.shape[1], frame.shape[0],
                              [0, 0, 0, 0], max_speed=1e9, now=idx / fps)
        if guard is not None and not guard.is_stable(frame, [d["bbox"] for d in dets]):
            crossing.reset_positions()
            continue
        crossing.update(dets, frame.shape[1], frame.shape[0], idx, idx / fps)
    cap.release()

    out = Path(args.out) if args.out else video.parent / "eventos_linha"
    out.mkdir(parents=True, exist_ok=True)
    stem = "_".join(video.stem.split())
    with open(out / f"{stem}_eventos.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["linha", "track_id", "classe", "sentido", "frame", "tempo_s"])
        wr.writeheader()
        wr.writerows(ev.as_dict() for ev in crossing.events)

    unstable = guard.unstable_ratio if guard else None
    report = {
        "video": video.name, "frames": idx, "fps": round(fps, 2),
        "linhas": [{"nome": ln.name, "p1": ln.p1, "p2": ln.p2, "sentidos": ln.direction_labels} for ln in lines],
        "eventos": len(crossing.events), "resumo": crossing.summary(),
        "frames_instaveis_fracao": round(unstable, 3) if unstable is not None else None,
        "adequado_para_linha_estatica": (unstable is None) or unstable <= args.max_unstable,
        "observacao": "Eventos de circulação; não indicam infração.",
    }
    (out / f"{stem}_eventos.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
