"""
process_videos.py — Processa vídeos gravados frame a frame (offline) com o mesmo
pipeline do modo Live (COCO + CentroidTracker + linha de contagem) e gera:

  <saida>/<video>_anotado.mp4   vídeo anotado (caixas, IDs, linha, contador)
  <saida>/<video>_frames.csv    uma linha por frame: contagem de objetos por classe
  <saida>/resumo.csv            uma linha por vídeo: travessias, objetos únicos, médias por frame
  <saida>/resumo.json           o mesmo, com a configuração usada (reprodutibilidade)
  <saida>/capacete_recortes/    1 recorte por moto rastreada (o maior/mais próximo), em
                                resolução original, com margem acima para incluir o piloto

Uso (a partir da raiz do repositório, com o venv):
    python scripts/process_videos.py [--videos videos_local] [--out videos_local/processados]
                                     [--line 0 0.6 1 0.6] [--dist-meters 30] [--max-width 1280]

Velocidade: desligada por padrão. Com câmera na mão (celular) o movimento da câmera
entra no cálculo e o km/h não tem significado. Use --speed só com câmera fixa e
--dist-meters calibrado (metros reais equivalentes à altura do quadro).

Objetos "únicos": só conta rastros com pelo menos --min-track-frames frames; a classe
do rastro é a mais frequente entre os frames (evita contar pisca-pisca de detecção).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SERVICE = REPO / "vision-platform" / "services" / "inference-service"
sys.path.insert(0, str(SERVICE))
os.environ.setdefault("RTSP_URL", "disabled://offline")
os.environ.setdefault("COCO_MODEL_PATH", str(REPO / "models_local" / "yolov8n.onnx"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402,F401

from api.live import CentroidTracker, VIDEO_EXTS, _draw_detections  # noqa: E402
from infrastructure.detectors.coco_detector import COCODetector  # noqa: E402

TRACKED = ("car", "motorcycle", "bus", "truck", "bicycle", "person")


def process(path: Path, out_dir: Path, detector: COCODetector, line: list[float],
            dist_m: float, max_w: int, show_speed: bool = False, min_track: int = 5) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"não abre: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker = CentroidTracker(max_disappeared=15, max_distance=90)
    writer = None
    per_frame_rows = []
    track_labels: dict[int, Counter] = {}   # track_id → votos de classe por frame
    crossings: Counter = Counter()
    display_name = " ".join(path.name.split())  # iPhone usa U+202F; putText não desenha
    max_in_frame: Counter = Counter()
    best_moto: dict[int, tuple[float, int, "np.ndarray"]] = {}  # tid → (área, frame, recorte)
    speeds = []
    t0 = time.time()
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        orig = frame
        h, w = frame.shape[:2]
        if w > max_w:
            frame = cv2.resize(frame, (max_w, int(h * max_w / w)))

        dets = detector.detect(frame)
        dets = tracker.update(dets, frame.shape[1], frame.shape[0], line,
                              max_speed=1e9, dist_meters=dist_m, now=idx / fps)

        counts = Counter(d["label"] for d in dets if d["label"] in TRACKED)
        for d in dets:
            lbl, tid = d["label"], d.get("track_id")
            if lbl in TRACKED and tid is not None:
                track_labels.setdefault(tid, Counter())[lbl] += 1
            if lbl == "motorcycle" and tid is not None:
                x1, y1, x2, y2 = d["bbox"]
                area = (x2 - x1) * (y2 - y1)
                if area > best_moto.get(tid, (0,))[0]:
                    bw, bh = x2 - x1, y2 - y1
                    cx1, cx2 = max(0.0, x1 - 0.25 * bw), min(1.0, x2 + 0.25 * bw)
                    cy1, cy2 = max(0.0, y1 - 1.2 * bh), min(1.0, y2 + 0.05 * bh)
                    H0, W0 = orig.shape[:2]
                    crop = orig[int(cy1 * H0):int(cy2 * H0), int(cx1 * W0):int(cx2 * W0)].copy()
                    if crop.size:
                        best_moto[tid] = (area, idx, crop)
            if d.get("just_crossed"):
                crossings[lbl] += 1
                if d.get("speed_kmh"):
                    speeds.append(d["speed_kmh"])
            if not show_speed:
                d["speed_kmh"] = 0.0
                d.pop("is_speed_violation", None)
                d.pop("display_label", None)
                if d.get("category") == "speed_violation":
                    d["category"] = "vehicle"
        for k, v in counts.items():
            max_in_frame[k] = max(max_in_frame[k], v)
        per_frame_rows.append({"frame": idx, "t_s": round(idx / fps, 3),
                               **{k: counts.get(k, 0) for k in TRACKED},
                               "cruzamentos_acumulados": tracker.unique_vehicle_count})

        annotated = _draw_detections(frame.copy(), dets, tracker=tracker, line_coords=line)
        caption = f"{display_name}  frame {idx}/{total}  veiculos na linha: {tracker.unique_vehicle_count}"
        for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.putText(annotated, caption, (12, annotated.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thick)
        if writer is None:
            writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_anotado.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (annotated.shape[1], annotated.shape[0]))
        writer.write(annotated)

    cap.release()
    if writer is not None:
        writer.release()

    with open(out_dir / f"{path.stem}_frames.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_frame_rows[0].keys()) if per_frame_rows else ["frame"])
        wr.writeheader()
        wr.writerows(per_frame_rows)

    crops_dir = out_dir / "capacete_recortes"
    crops_dir.mkdir(exist_ok=True)
    crops = []
    for tid, (_, fno, crop) in sorted(best_moto.items()):
        if sum(track_labels.get(tid, Counter()).values()) < min_track:
            continue
        name = f"{display_name.replace(' ', '_').rsplit('.', 1)[0]}_moto{tid:03d}_f{fno:05d}.jpg"
        cv2.imwrite(str(crops_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        crops.append({"arquivo": name, "track_id": tid, "frame": fno, "t_s": round(fno / fps, 2)})

    n = max(1, idx)
    unique = Counter(c.most_common(1)[0][0] for c in track_labels.values() if sum(c.values()) >= min_track)
    mean_per_frame = {k: round(sum(r[k] for r in per_frame_rows) / n, 2) for k in TRACKED}
    return {
        "video": path.name,
        "frames": idx,
        "duracao_s": round(idx / fps, 1),
        "fps_video": round(fps, 2),
        "veiculos_na_linha": tracker.unique_vehicle_count,
        "cruzamentos_por_classe": dict(crossings),
        "unicos_rastreados": {k: unique.get(k, 0) for k in TRACKED},
        "max_por_frame": dict(max_in_frame),
        "media_por_frame": mean_per_frame,
        "velocidade_media_kmh_na_linha": (round(sum(speeds) / len(speeds), 1) if speeds else None) if show_speed else None,
        "tempo_processamento_s": round(time.time() - t0, 1),
        "recortes_moto": crops,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default=str(REPO / "videos_local"))
    ap.add_argument("--out", default=str(REPO / "videos_local" / "processados"))
    ap.add_argument("--line", nargs=4, type=float, default=[0.0, 0.6, 1.0, 0.6],
                    metavar=("X1", "Y1", "X2", "Y2"), help="linha de contagem normalizada [0-1]")
    ap.add_argument("--dist-meters", type=float, default=30.0)
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--speed", action="store_true", help="mostra/registra km/h (só câmera fixa e calibrada)")
    ap.add_argument("--min-track-frames", type=int, default=5)
    ap.add_argument("--only", nargs="*", help="processa só arquivos cujo nome contém algum destes trechos (ex.: C005)")
    args = ap.parse_args()

    videos_dir, out_dir = Path(args.videos), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = COCODetector()
    if detector.session is None:
        sys.exit("modelo COCO não encontrado (models_local/yolov8n.onnx)")

    files = sorted(p for p in videos_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_EXTS
                   and (not args.only or any(s in p.name for s in args.only)))
    results = []
    for p in files:
        r = process(p, out_dir, detector, args.line, args.dist_meters, args.max_width,
                    show_speed=args.speed, min_track=args.min_track_frames)
        results.append(r)
        print(f"{r['video']}: {r['frames']} frames, {r['veiculos_na_linha']} na linha, "
              f"únicos={r['unicos_rastreados']}, {r['tempo_processamento_s']}s", flush=True)

    flat = [{**{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
             **{f"unicos_{k}": v for k, v in r["unicos_rastreados"].items()},
             **{f"media_frame_{k}": v for k, v in r["media_por_frame"].items()}} for r in results]
    if flat:
        with open(out_dir / "resumo.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            wr.writeheader()
            wr.writerows(flat)
    config = {"linha": args.line, "dist_meters": args.dist_meters, "max_width": args.max_width,
              "velocidade": args.speed, "min_track_frames": args.min_track_frames,
              "modelo": os.environ["COCO_MODEL_PATH"]}
    (out_dir / "resumo.json").write_text(json.dumps({"config": config, "videos": results},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ok → {out_dir}")


if __name__ == "__main__":
    main()
