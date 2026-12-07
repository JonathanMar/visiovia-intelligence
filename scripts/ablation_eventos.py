"""
ablation_eventos.py — Ablação do pós-processamento de eventos (sem treino de modelo).

Mede, nos vídeos gravados, quanto cada etapa do pipeline muda o NÚMERO DE EVENTOS
gerados, mantendo fixos os modelos (yolov8n.onnx e helmet.onnx), a resolução e os
limiares. Cada vídeo é lido uma única vez; todas as variantes recebem as MESMAS
detecções, então as diferenças vêm só da etapa ablada.

Contagem na linha virtual (veículos: car, motorcycle, bus, truck, bicycle):
  L0  detector sem rastreador   cada detecção cujo centro está a ≤ 2% da altura da
                                linha conta (unidade = detecção por quadro)
  L1  + rastreador + linha      um evento por track ao cruzar a linha (sem histerese)
  L2  + histerese (6 px)        idem, ignorando oscilações junto à linha
  L3  + proteção de movimento   idem, sem eventos enquanto a câmera se move (configuração atual do Live)
  LR  contador do rastreador    CentroidTracker.unique_vehicle_count (usado por scripts/process_videos.py)

Capacete (motos rastreadas com altura ≥ 48 px, modelo a cada 4 quadros, conf ≥ 0,40):
  H0  por inferência            cada inferência "sem capacete" vira alerta
  H1  por track, 1 voto         primeira decisão de cada moto
  H2  por track, 3 votos        votação temporal (configuração atual do Live)

Sem gabarito, a ablação mostra a inflação de eventos de cada variante; com o
gabarito de contagem (validacao/ground_truth.json), o relatório calcula o MAE de cada
variante de contagem.

Uso (raiz do repositório, venv do projeto):
    python scripts/ablation_eventos.py [--videos videos_local] [--out validacao/ablacao]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SERVICE = REPO / "vision-platform" / "services" / "inference-service"
sys.path.insert(0, str(SERVICE))
os.environ.setdefault("RTSP_URL", "disabled://offline")
os.environ.setdefault("COCO_MODEL_PATH", str(REPO / "models_local" / "yolov8n.onnx"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from api.live import CentroidTracker, VIDEO_EXTS  # noqa: E402
from domain.line_crossing import CameraMotionGuard, LineCrossingDetector, VirtualLine  # noqa: E402
from infrastructure.detectors.coco_detector import COCODetector  # noqa: E402
from infrastructure.detectors.helmet_live import NO_HELMET, best_helmet_class, rider_crop_box  # noqa: E402
from infrastructure.detectors.onnx_detector import ONNXDetector  # noqa: E402

VEHICLES = ("car", "motorcycle", "bus", "truck", "bicycle")
HELMET_CONF, HELMET_EVERY_N, HELMET_MIN_VOTES, HELMET_MIN_BOX_PX = 0.40, 4, 3, 48
NAIVE_BAND = 0.02
COUNT_VARIANTS = {
    "L0": "detector sem rastreador (detecções por quadro na faixa da linha)",
    "L1": "+ rastreador + linha (evento único por track, sem histerese)",
    "L2": "+ histerese de 6 px",
    "L3": "+ proteção contra movimento da câmera (configuração atual)",
    "LR": "contador do CentroidTracker (usado no processamento offline)",
}
HELMET_VARIANTS = {
    "H0": "por inferência (cada resultado 'sem capacete' vira alerta)",
    "H1": "por track, 1 voto",
    "H2": "por track, 3 votos (configuração atual)",
}


def helmet_events(votes_by_track: dict[int, list[str]]) -> dict[str, int]:
    """Aplica as três regras de decisão às sequências de votos de cada moto."""
    h0 = sum(v.count(NO_HELMET) for v in votes_by_track.values())
    h1 = sum(1 for v in votes_by_track.values() if v and v[0] == NO_HELMET)
    h2 = 0
    for seq in votes_by_track.values():             # replica TrackSpecialistChecker.update
        c, reported = Counter(), False
        for vote in seq:
            c[vote] += 1
            if sum(c.values()) >= HELMET_MIN_VOTES and c.most_common(1)[0][0] == NO_HELMET and not reported:
                reported = True
        h2 += reported
    return {"H0": h0, "H1": h1, "H2": h2}


def process(path: Path, coco: COCODetector, helmet: ONNXDetector | None, line: list[float], max_w: int) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"não abre: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = CentroidTracker(max_disappeared=15, max_distance=90)
    guard = CameraMotionGuard()
    detectors: dict[str, LineCrossingDetector] = {}
    naive = 0
    last_helmet: dict[int, int] = {}
    votes: dict[int, list[str]] = {}
    idx, unstable, t0 = 0, 0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        h, w = frame.shape[:2]
        if w > max_w:
            frame = cv2.resize(frame, (max_w, int(h * max_w / w)))
        fh, fw = frame.shape[:2]
        if not detectors:
            for name, margin in (("L1", 0.0), ("L2", 6.0), ("L3", 6.0)):
                ln = VirtualLine.from_normalized("linha", line, fw, fh, margin_px=margin)
                detectors[name] = LineCrossingDetector([ln], classes=VEHICLES)
            ref = VirtualLine.from_normalized("linha", line, fw, fh)

        dets = coco.detect(frame)
        dets = tracker.update(dets, fw, fh, line, max_speed=1e9, dist_meters=30.0, now=idx / fps)

        for d in dets:                                   # L0: sem rastreador
            if d.get("label") in VEHICLES:
                x1, y1, x2, y2 = d["bbox"]
                if abs(ref.signed_distance(((x1 + x2) / 2 * fw, (y1 + y2) / 2 * fh))) <= NAIVE_BAND * fh:
                    naive += 1
        detectors["L1"].update(dets, fw, fh, idx, idx / fps)
        detectors["L2"].update(dets, fw, fh, idx, idx / fps)
        stable = guard.is_stable(frame, [d["bbox"] for d in dets if d.get("bbox")])
        if stable:
            detectors["L3"].update(dets, fw, fh, idx, idx / fps)
        else:
            unstable += 1
            detectors["L3"].reset_positions()

        if helmet is not None:                           # capacete por moto rastreada
            for d in dets:
                tid = d.get("track_id")
                if d.get("label") != "motorcycle" or tid is None:
                    continue
                x1, y1, x2, y2 = d["bbox"]
                if (y2 - y1) * fh < HELMET_MIN_BOX_PX or idx - last_helmet.get(tid, -10**9) < HELMET_EVERY_N:
                    continue
                last_helmet[tid] = idx
                cx1, cy1, cx2, cy2 = rider_crop_box(d["bbox"])
                crop = frame[int(cy1 * fh):int(cy2 * fh), int(cx1 * fw):int(cx2 * fw)]
                if crop.size == 0:
                    continue
                outputs, _ = helmet.predict_with_metadata(np.ascontiguousarray(crop))
                best = best_helmet_class(outputs, HELMET_CONF)
                if best is not None:
                    votes.setdefault(tid, []).append({0: "com_capacete", 1: NO_HELMET}[best[0]])
    cap.release()

    return {
        "video": path.name,
        "frames": idx,
        "duration_s": round(idx / fps, 1),
        "camera_unstable_frac": round(unstable / idx, 4) if idx else None,
        "counting": {"L0": naive, "L1": len(detectors["L1"].events) if detectors else 0,
                     "L2": len(detectors["L2"].events) if detectors else 0,
                     "L3": len(detectors["L3"].events) if detectors else 0,
                     "LR": tracker.unique_vehicle_count},
        "helmet": {**helmet_events(votes), "motos_avaliadas": len(votes),
                   "inferencias": sum(len(v) for v in votes.values())},
        "processing_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default=str(REPO / "videos_local"))
    ap.add_argument("--out", default=str(REPO / "validacao" / "ablacao"))
    ap.add_argument("--line", nargs=4, type=float, default=[0.0, 0.6, 1.0, 0.6])
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()

    vids = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if args.only:
        vids = [p for p in vids if any(s in p.name for s in args.only)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    coco = COCODetector()
    if coco.session is None:
        sys.exit("[erro] yolov8n.onnx não carregou: a ablação exige o modelo real (sem detecções simuladas).")
    helmet_path = REPO / "models_local" / "helmet.onnx"
    helmet = ONNXDetector(model_path=str(helmet_path), input_width=640, input_height=640, allow_mock=False)
    if helmet.session is None:
        print("[aviso] helmet.onnx indisponível: variantes H não serão medidas")
        helmet = None

    results = []
    for p in vids:
        print(f"[ablação] {p.name} ...", flush=True)
        r = process(p, coco, helmet, args.line, args.max_width)
        print(f"   contagem {r['counting']} | capacete {r['helmet']} | {r['processing_s']} s", flush=True)
        results.append(r)

    totals = {"counting": {k: sum(r["counting"][k] for r in results) for k in COUNT_VARIANTS},
              "helmet": {k: sum(r["helmet"][k] for r in results) for k in HELMET_VARIANTS}}
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ""
    doc = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit or None,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "config": {"line": args.line, "max_width": args.max_width, "naive_band_frac": NAIVE_BAND,
                   "tracker": {"max_distance_px": 90, "max_disappeared_frames": 15},
                   "helmet": {"conf": HELMET_CONF, "every_n": HELMET_EVERY_N, "min_votes": HELMET_MIN_VOTES,
                              "min_box_px": HELMET_MIN_BOX_PX},
                   "models": {"coco": os.environ["COCO_MODEL_PATH"], "helmet": str(helmet_path)}},
        "variants": {"counting": COUNT_VARIANTS, "helmet": HELMET_VARIANTS},
        "videos": results,
        "totals": totals,
        "note": ("Ablação do pós-processamento com modelos fixos. Sem gabarito, mostra quantos eventos cada "
                 "variante gera; o erro de contagem (MAE) por variante exige o gabarito manual por vídeo."),
    }
    (out / "ablacao.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "ablacao.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["video", "frames", "duracao_s", "frac_camera_movendo", *COUNT_VARIANTS, *HELMET_VARIANTS,
                     "motos_avaliadas", "inferencias_capacete"])
        for r in results:
            wr.writerow([r["video"], r["frames"], r["duration_s"], r["camera_unstable_frac"],
                         *(r["counting"][k] for k in COUNT_VARIANTS), *(r["helmet"][k] for k in HELMET_VARIANTS),
                         r["helmet"]["motos_avaliadas"], r["helmet"]["inferencias"]])
        wr.writerow(["TOTAL", "", "", "", *(totals["counting"][k] for k in COUNT_VARIANTS),
                     *(totals["helmet"][k] for k in HELMET_VARIANTS), "", ""])
    print(f"[ablação] totais: {totals}\n[ablação] salvo em {out}")


if __name__ == "__main__":
    main()
