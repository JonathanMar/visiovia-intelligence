"""
reporting.py — Relatório científico da validação (protocolo do TCC).

Endpoints:
  GET  /api/validation/report        métricas por classe, matriz de confusão, contagens,
                                     velocidade estimada e erro de contagem (MAE)
  GET  /api/validation/export        relatório + configuração do experimento (JSON ou CSV)
  GET  /api/validation/ground-truth  gabarito manual de contagem por câmera/vídeo
  POST /api/validation/ground-truth  grava/atualiza o gabarito de uma câmera/vídeo

As fórmulas estão em domain/evaluation.py; as definições, em
docs/PROTOCOLO_AVALIACAO_TCC.md.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import platform
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.settings import settings
from domain.evaluation import (
    BACKGROUND, actual_class, confusion_matrix, count_errors, describe,
    per_class_metrics, precision_recall_f1, to_units, wilson_interval,
)
from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/validation")

CLASS_NAMES = {
    "helmet_violation": "sem capacete", "helmet_ok": "com capacete",
    "seatbelt_violation": "sem cinto", "seatbelt_ok": "com cinto",
    "wrong_way_violation": "contramão", "speed_violation": "excesso de velocidade (estimado)",
    "illegal_parking_violation": "estacionamento proibido", "sidewalk_violation": "veículo na calçada",
    "pedestrian_priority_violation": "não deu preferência ao pedestre", "crosswalk_stop_violation": "parado na faixa",
    "moto_overload_violation": "moto com mais de um passageiro",
    "forbidden_crossing_violation": "movimento proibido", "stop_sign_violation": "não parou no PARE",
    "animal_abandoned_violation": "animal abandonado ao sair do veículo", "animal_transport_violation": "animal solto em veículo em movimento",
    "phone_violation": "celular ao volante",
    "bike_lane_violation": "veículo na ciclofaixa",
    "bus_lane_violation": "veículo na faixa de ônibus",
    "bus_stop_violation": "parado no ponto de ônibus",
    "intersection_block_violation": "parado no cruzamento",
    "solid_line_violation": "cruzou linha contínua",
    "red_light_violation": "avançou o sinal vermelho",
    "vehicle": "veículo", "motorcycle": "moto", "person": "pessoa", BACKGROUND: "fundo (nada da classe)",
}
# Grupos da matriz de confusão (a classe FUNDO é acrescentada automaticamente)
MATRIX_GROUPS = {
    "capacete": ["helmet_violation", "helmet_ok"],
    "cinto": ["seatbelt_violation", "seatbelt_ok"],
    "geral": ["vehicle", "motorcycle", "person"],
    "eventos": ["wrong_way_violation", "speed_violation"],
    "zonas": ["illegal_parking_violation", "sidewalk_violation", "pedestrian_priority_violation",
              "crosswalk_stop_violation", "moto_overload_violation"],
    "faixas e cruzamento": ["bike_lane_violation", "bus_lane_violation", "bus_stop_violation",
                            "intersection_block_violation"],
    "linhas de regra": ["forbidden_crossing_violation", "stop_sign_violation", "solid_line_violation",
                        "red_light_violation"],
    "animais": ["animal_abandoned_violation", "animal_transport_violation"],
    "celular": ["phone_violation"],
}
INFRACTIONS = ("helmet_violation", "seatbelt_violation", "wrong_way_violation", "speed_violation",
               "illegal_parking_violation", "sidewalk_violation", "pedestrian_priority_violation",
               "crosswalk_stop_violation", "moto_overload_violation",
               "forbidden_crossing_violation", "stop_sign_violation",
               "animal_abandoned_violation", "animal_transport_violation", "phone_violation",
               "bike_lane_violation", "bus_lane_violation", "bus_stop_violation",
               "intersection_block_violation", "solid_line_violation", "red_light_violation")
_gt_lock = threading.Lock()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Classes ─────────────────────────────────────────────────────────────────

def class_of(category: Optional[str], label: Optional[str], source_model: Optional[str]) -> Optional[str]:
    """Classe de avaliação: o modelo de capacete grava 'com capacete' como category=motorcycle."""
    if label == "BikesHelmets" and (source_model or "").startswith("helmet"):
        return "helmet_ok"
    return category


def _records(db: Session, camera_id: Optional[str], category: Optional[str]) -> list[dict]:
    q = db.query(DetectionModel.id, DetectionModel.camera_id, DetectionModel.track_id,
                 DetectionModel.pred_category, DetectionModel.pred_label, DetectionModel.category,
                 DetectionModel.label, DetectionModel.source_model, DetectionModel.is_correct)
    if camera_id:
        q = q.filter(DetectionModel.camera_id == camera_id)
    out = []
    for rid, cam, tid, pcat, plab, cat, lab, src, ok in q.all():
        # Predição original (gravada na 1ª validação); sem ela, o registro nunca foi corrigido.
        pred = class_of(pcat, plab, src) if pcat else class_of(cat, lab, src)
        if category and pred != category:
            continue
        out.append({"id": rid, "camera_id": cam, "track_id": tid, "pred": pred,
                    "final": class_of(cat, lab, src), "is_correct": ok})
    return out


# ── Gabarito de contagem ────────────────────────────────────────────────────

class GroundTruthRequest(BaseModel):
    camera_id: str = Field(..., min_length=1, description="câmera ou vídeo (ex.: video:A001_..._C001.mov)")
    ground_truth_vehicle_count: Optional[int] = Field(None, ge=0)
    ground_truth_motorcycle_count: Optional[int] = Field(None, ge=0)
    ground_truth_events: dict[str, int] = Field(default_factory=dict,
                                                description="ocorrências reais por infração, ex. {'helmet_violation': 2}")
    system_vehicle_count: Optional[int] = Field(None, ge=0, description="opcional: contagem do sistema, se não houver resumo offline")
    notes: Optional[str] = None


def load_ground_truth(path: Optional[str] = None) -> list[dict]:
    p = Path(path or settings.GROUND_TRUTH_PATH)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning("Gabarito ilegível (%s): %s", p, e)
        return []
    return data.get("entries", []) if isinstance(data, dict) else []


def save_ground_truth(entry: dict, path: Optional[str] = None) -> list[dict]:
    """Insere ou substitui a entrada da mesma camera_id. Gravação atômica."""
    p = Path(path or settings.GROUND_TRUTH_PATH)
    with _gt_lock:
        entries = [e for e in load_ground_truth(str(p)) if e.get("camera_id") != entry["camera_id"]]
        entries.append(entry)
        entries.sort(key=lambda e: e.get("camera_id", ""))
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"schema": 1, "entries": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    return entries


def offline_vehicle_counts(path: Optional[str] = None) -> dict[str, int]:
    """{'video:<arquivo>': veículos na linha} do resumo do processamento offline (scripts/process_videos.py)."""
    p = Path(path or settings.OFFLINE_VIDEO_SUMMARY)
    if not p.exists():
        return {}
    out = {}
    try:
        with p.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    out[f"video:{row['video']}"] = int(float(row["veiculos_na_linha"]))
                except (KeyError, ValueError):
                    continue
    except OSError:
        return {}
    return out


def counting_report(entries: list[dict], offline: dict[str, int]) -> dict:
    pairs, rows = [], []
    for e in entries:
        cam = e.get("camera_id")
        system = e.get("system_vehicle_count")
        source = "informada no gabarito" if system is not None else None
        if system is None and cam in offline:
            system, source = offline[cam], "resumo do processamento offline"
        pairs.append((cam, system, e.get("ground_truth_vehicle_count")))
        rows.append({"camera_id": cam, "system_vehicle_count": system, "system_source": source,
                     "ground_truth_vehicle_count": e.get("ground_truth_vehicle_count")})
    errs = count_errors(pairs)
    return {**errs, "rows": rows,
            "definition": ("Contagem = veículos (carros, motos, ônibus, caminhões, bicicletas) que cruzam a "
                           "linha virtual, um por objeto rastreado. MAE = média de |sistema − real| por vídeo; "
                           "acerto global = 1 − Σ|erro| / Σ real.")}


# ── Relatório ───────────────────────────────────────────────────────────────

def _fmt_metrics(m: dict) -> dict:
    return {**m, "name": CLASS_NAMES.get(m.get("class"), m.get("class"))}


def build_report(db: Session, camera_id: Optional[str] = None, category: Optional[str] = None,
                 by: str = "event") -> dict:
    records = _records(db, camera_id, category)
    units = to_units(records, by=by)

    # Gabarito de ocorrências (para FN/revocação), restrito ao escopo do filtro
    gt_entries = load_ground_truth()
    scope = [e for e in gt_entries if not camera_id or e.get("camera_id") == camera_id]
    gt_cams = {e["camera_id"]: e for e in scope}
    gt_pos: dict = {}
    for e in scope:
        for cls, n in (e.get("ground_truth_events") or {}).items():
            gt_pos[cls] = gt_pos.get(cls, 0) + int(n)

    # Revocação só nas câmeras com gabarito daquela classe: TP restrito a elas
    by_class = per_class_metrics(units)
    pending = {}
    for r in records:
        if r["is_correct"] is None:
            pending[r["pred"]] = pending.get(r["pred"], 0) + 1
    classes = []
    for cls in sorted(set(by_class) | set(gt_pos) | set(pending), key=lambda c: (c not in INFRACTIONS, c or "")):
        if cls is None:
            continue
        m = by_class.get(cls) or {"n": 0, **precision_recall_f1(0, 0)}
        # Precisão: todas as unidades validadas no filtro. Revocação/F1: só no escopo com gabarito
        # (câmeras/vídeos com nº real de ocorrências da classe), com TP/FP/FN do MESMO escopo.
        with_gt = None
        if cls in gt_pos:
            cams = sorted(c for c, e in gt_cams.items() if cls in (e.get("ground_truth_events") or {}))
            sub = [u for u in units if u["camera_id"] in cams and u["pred"] == cls]
            tp = sum(1 for u in sub if u["correct"] and u["actual"] == cls)
            pend_in = sum(1 for r in records if r["pred"] == cls and r["camera_id"] in cams and r["is_correct"] is None)
            with_gt = {"cameras": cams, "ground_truth_positives": gt_pos[cls], "pending_in_scope": pend_in,
                       **precision_recall_f1(tp, len(sub) - tp, max(gt_pos[cls] - tp, 0)),
                       "coverage": ("parcial: há detecções pendentes nas câmeras com gabarito; FN superestimado"
                                    if pend_in else "completa: todas as detecções do escopo validadas")}
        classes.append(_fmt_metrics({"class": cls, **m, "pending": pending.get(cls, 0),
                                     "reliable": m["n"] >= 30, "with_ground_truth": with_gt,
                                     "by_origin": origin_breakdown(units, cls)}))

    pairs = [(u["pred"], u["actual"]) for u in units]
    matrices = {}
    for name, labels in MATRIX_GROUPS.items():
        sub = [(p, a) for p, a in pairs if p in labels]
        if sub:
            cm = confusion_matrix(sub, labels)
            cm["names_rows"] = [CLASS_NAMES.get(c, c) for c in cm["rows_predicted"]]
            cm["names_cols"] = [CLASS_NAMES.get(c, c) for c in cm["cols_actual"]]
            matrices[name] = cm

    n_units = len(units)
    n_ok = sum(1 for u in units if u["correct"])
    lo, hi = wilson_interval(n_ok, n_units)

    # Contagens por fonte e categoria (registros brutos)
    by_source: dict = {}
    for r in records:
        s = by_source.setdefault(r["camera_id"], {"total": 0, "validated": 0, "pending": 0, "by_class": {}})
        s["total"] += 1
        s["validated" if r["is_correct"] is not None else "pending"] += 1
        s["by_class"][r["pred"] or "?"] = s["by_class"].get(r["pred"] or "?", 0) + 1

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "filters": {"camera_id": camera_id, "category": category, "by": by},
        "unit_definition": ("evento = registros do mesmo objeto rastreado (câmera + track_id + classe predita); "
                            "correto por maioria estrita dos registros validados (empate = incorreto). "
                            "Registros sem track_id contam um a um."
                            if by == "event" else "detecção = cada registro validado conta uma vez"),
        "units_validated": n_units,
        "records_total": len(records),
        "records_pending": sum(1 for r in records if r["is_correct"] is None),
        "accuracy": {"n": n_units, "correct": n_ok, "value": n_ok / n_units if n_units else None,
                     "ci95": [lo, hi]},
        "classes": classes,
        "confusion_matrices": matrices,
        "by_source": [{"camera_id": k, **v} for k, v in sorted(by_source.items())],
        "speed": speed_report(db, camera_id),
        "counting": counting_report(scope, offline_vehicle_counts()),
        "ablation": load_ablation(),
        "notes": [
            "Precisão = TP / (TP + FP) sobre unidades validadas; IC 95% de Wilson.",
            "Revocação e F1 só existem quando há gabarito de ocorrências (FN) para a classe.",
            "Velocidade é ESTIMADA (escala pelo comprimento típico de cada classe de veículo, sem homografia); não é medição legal.",
            "Classe 'fundo': o avaliador marcou incorreto sem indicar outra classe.",
        ],
    }


def origin_of(camera_id: Optional[str]) -> str:
    """Origem das imagens: separa dados de campo de imagens de datasets (não independentes do treino)."""
    c = camera_id or ""
    if c.startswith("lote:"):
        return "lote (imagens de dataset)"
    if c.startswith("video:"):
        return "vídeo gravado (campo)"
    if c.startswith("upload"):
        return "upload avulso"
    return "câmera ao vivo"


def origin_breakdown(units: list[dict], cls: str) -> list[dict]:
    acc: dict = {}
    for u in units:
        if u["pred"] != cls:
            continue
        o = acc.setdefault(origin_of(u["camera_id"]), [0, 0])
        o[0 if (u["correct"] and u["actual"] == cls) else 1] += 1
    return [{"origin": k, "n": tp + fp, **precision_recall_f1(tp, fp)} for k, (tp, fp) in sorted(acc.items())]


def speed_report(db: Session, camera_id: Optional[str]) -> dict:
    q = db.query(DetectionModel.speed_kmh, DetectionModel.category).filter(DetectionModel.speed_kmh.isnot(None),
                                                                          DetectionModel.speed_kmh > 0)
    if camera_id:
        q = q.filter(DetectionModel.camera_id == camera_id)
    rows = q.all()
    stats = describe(r[0] for r in rows)
    live = _live_config()
    return {
        "label": "Velocidade estimada (km/h, proxy)",
        "stats": stats,
        "violations_estimated": sum(1 for r in rows if r[1] == "speed_violation"),
        "calibration": {"vehicle_length_m": _vehicle_lengths(), "max_speed_kmh": live.get("max_speed")},
        "warning": ("Estimativa pelo deslocamento no último segundo medido em comprimentos do próprio veículo "
                    "(carro 4,5 m, moto 2 m, ônibus 12 m, caminhão 7 m), sem homografia; erra com veículos fora "
                    "do tamanho típico e em vista de frente. Desativada em vídeos gravados com câmera na mão e "
                    "nas câmeras públicas sem calibração. Não tem validade metrológica nem legal."),
    }


def load_ablation(path: Optional[str] = None) -> Optional[dict]:
    p = Path(path or settings.ABLATION_PATH)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ── Reprodutibilidade ───────────────────────────────────────────────────────

_hash_cache: dict = {}


def file_fingerprint(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _hash_cache:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _hash_cache[key] = h.hexdigest()
    return {"path": str(p), "exists": True, "size_bytes": st.st_size,
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
            "sha256": _hash_cache[key]}


def git_info() -> dict:
    repo = getattr(settings, "_REPO_ROOT", None) or str(Path(__file__).resolve().parents[4])
    def run(*args):
        try:
            return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = run("rev-parse", "HEAD")
    return {"commit": commit or None, "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no")) if commit else None}


def _versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("onnxruntime", "numpy", "cv2", "fastapi", "sqlalchemy", "pydantic"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = None
    return out


def _vehicle_lengths() -> dict:
    try:
        from api.live import VEHICLE_LENGTH_M
        return dict(VEHICLE_LENGTH_M)
    except Exception:
        return {}


def _live_config() -> dict:
    try:
        from api.live import _live_state
        return {k: _live_state.get(k) for k in ("line_coords", "max_speed", "allowed_direction",
                                                 "camera_id")}
    except Exception:
        return {}


def experiment_config() -> dict:
    s = settings
    models = {
        "coco": {"file": file_fingerprint(s.COCO_MODEL_PATH), "input": [s.COCO_INPUT_WIDTH, s.COCO_INPUT_HEIGHT],
                 "confidence": s.COCO_CONFIDENCE_THRESHOLD},
        "helmet": {"file": file_fingerprint(s.MODEL_PATH), "input": [s.INPUT_WIDTH, s.INPUT_HEIGHT],
                   "confidence_live": s.LIVE_HELMET_CONF},
        "seatbelt": {"file": file_fingerprint(s.SEATBELT_MODEL_PATH),
                     "input": [s.SEATBELT_INPUT_WIDTH, s.SEATBELT_INPUT_HEIGHT], "confidence_live": s.LIVE_HELMET_CONF},
    }
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info(),
        "versions": _versions(),
        "models": models,
        "pipeline": {
            "target_fps": s.TARGET_FPS, "frame_skip": s.FRAME_SKIP, "specialist_conf_upload": s.SPECIALIST_CONF,
            "helmet_every_n": s.LIVE_HELMET_EVERY_N, "helmet_min_votes": s.LIVE_HELMET_MIN_VOTES,
            "helmet_min_box_px": s.LIVE_HELMET_MIN_BOX_PX, "seatbelt_min_box_px": s.LIVE_SEATBELT_MIN_BOX_PX,
            "tracker": {"max_distance_px": 90, "max_disappeared_frames": 15},
            "line_hysteresis_px": 6,
            "camera_motion_guard": {"max_shift_frac": 0.004, "settle_frames": 5},
            "counting_line_y_default": s.COUNTING_LINE_Y,
        },
        "live_session": _live_config(),
        "storage": {"save_frames": s.SAVE_FRAMES, "frames_dir": s.FRAMES_DIR, "sqlite_path": s.SQLITE_PATH},
        "ground_truth_path": s.GROUND_TRUTH_PATH,
    }


def report_to_csv(report: dict, config: dict) -> str:
    """CSV longo e legível: seção, item, métrica, valor."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["secao", "item", "metrica", "valor"])
    pct = lambda v: "" if v is None else round(100 * v, 1)
    for c in report["classes"]:
        item = f'{c["name"]} ({c["class"]})'
        for k, v in (("n", c["n"]), ("TP", c["tp"]), ("FP", c["fp"]),
                     ("precisao_%", pct(c["precision"])),
                     ("precisao_ic95_inf_%", pct(c["precision_ci95"][0])), ("precisao_ic95_sup_%", pct(c["precision_ci95"][1])),
                     ("pendentes", c["pending"]), ("amostra_>=30", "sim" if c["reliable"] else "não")):
            w.writerow(["classe", item, k, "" if v is None else v])
        for o in c["by_origin"]:
            w.writerow(["classe_por_origem", f'{item} | {o["origin"]}', "n|TP|precisao_%",
                        f'{o["n"]}|{o["tp"]}|{pct(o["precision"])}'])
        g = c.get("with_ground_truth")
        if g:
            for k, v in (("cameras", " ; ".join(g["cameras"])), ("TP", g["tp"]), ("FP", g["fp"]), ("FN", g["fn"]),
                         ("precisao_%", pct(g["precision"])), ("revocacao_%", pct(g["recall"])),
                         ("revocacao_ic95_%", f'{pct(g["recall_ci95"][0])}–{pct(g["recall_ci95"][1])}'),
                         ("f1", "" if g["f1"] is None else round(g["f1"], 4)), ("cobertura", g["coverage"])):
                w.writerow(["classe_com_gabarito", item, k, "" if v is None else v])
    a = report["accuracy"]
    w.writerow(["geral", "acurácia", "n", a["n"]])
    w.writerow(["geral", "acurácia", "valor_%", pct(a["value"])])
    w.writerow(["geral", "acurácia", "ic95_%", f"{pct(a['ci95'][0])}–{pct(a['ci95'][1])}" if a["n"] else ""])
    for name, cm in report["confusion_matrices"].items():
        for i, row in enumerate(cm["matrix"]):
            for j, v in enumerate(row):
                w.writerow([f"matriz_{name}", f'predito={cm["rows_predicted"][i]}', f'real={cm["cols_actual"][j]}', v])
    for s in report["by_source"]:
        w.writerow(["fonte", s["camera_id"], "registros", s["total"]])
        w.writerow(["fonte", s["camera_id"], "validados", s["validated"]])
    sp = report["speed"]
    for k, v in sp["stats"].items():
        w.writerow(["velocidade_estimada_proxy", "km/h", k, "" if v is None else round(v, 2)])
    w.writerow(["velocidade_estimada_proxy", "infrações", "excesso_estimado", sp["violations_estimated"]])
    ct = report["counting"]
    for row in ct["items"]:
        w.writerow(["contagem", row["id"], "sistema|real|erro", f'{row["system"]}|{row["ground_truth"]}|{row["error"]:+g}'])
    w.writerow(["contagem", "todos", "MAE", "" if ct["mae"] is None else round(ct["mae"], 3)])
    w.writerow(["contagem", "todos", "acerto_global_%", pct(ct["global_accuracy"])])
    w.writerow(["config", "git", "commit", config["git"].get("commit") or ""])
    w.writerow(["config", "git", "alteracoes_nao_commitadas", config["git"].get("dirty")])
    w.writerow(["config", "data", "timestamp_utc", config["timestamp_utc"]])
    for name, m in config["models"].items():
        f = m["file"]
        w.writerow(["config", f"modelo_{name}", "arquivo", f["path"]])
        w.writerow(["config", f"modelo_{name}", "sha256", f.get("sha256", "ausente")])
        w.writerow(["config", f"modelo_{name}", "bytes", f.get("size_bytes", "")])
    for k, v in config["pipeline"].items():
        w.writerow(["config", "pipeline", k, json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v])
    for k, v in config["live_session"].items():
        w.writerow(["config", "sessao_live", k, json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v])
    for k, v in config["versions"].items():
        w.writerow(["config", "versoes", k, v])
    return buf.getvalue()


# ── Endpoints ───────────────────────────────────────────────────────────────

def _check_by(by: str) -> Optional[JSONResponse]:
    if by not in ("event", "detection"):
        return JSONResponse(status_code=422, content={"detail": "by deve ser 'event' ou 'detection'"})
    return None


@router.get("/report")
def validation_report(camera_id: Optional[str] = Query(default=None),
                      category: Optional[str] = Query(default=None),
                      by: str = Query(default="event"), db: Session = Depends(get_db)):
    """Relatório do protocolo: P/R/F1 com IC 95% (Wilson), matriz de confusão, contagens, MAE."""
    err = _check_by(by)
    if err:
        return err
    return build_report(db, camera_id or None, category or None, by)


@router.get("/export")
def validation_export(format: str = Query(default="json"), camera_id: Optional[str] = Query(default=None),
                      category: Optional[str] = Query(default=None), by: str = Query(default="event"),
                      db: Session = Depends(get_db)):
    """Relatório + configuração do experimento (git, modelos com SHA-256, limiares, versões)."""
    err = _check_by(by)
    if err:
        return err
    report = build_report(db, camera_id or None, category or None, by)
    config = experiment_config()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if format == "csv":
        return Response(report_to_csv(report, config), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="relatorio_validacao_{stamp}.csv"'})
    body = json.dumps({"report": report, "experiment_config": config}, ensure_ascii=False, indent=2, default=str)
    return Response(body, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="relatorio_validacao_{stamp}.json"'})


@router.get("/ground-truth")
def get_ground_truth():
    entries = load_ground_truth()
    return {"entries": entries, "counting": counting_report(entries, offline_vehicle_counts()),
            "path": settings.GROUND_TRUTH_PATH}


@router.post("/ground-truth")
def post_ground_truth(req: GroundTruthRequest):
    now = datetime.now(timezone.utc).isoformat()
    old = next((e for e in load_ground_truth() if e.get("camera_id") == req.camera_id), None)
    unknown = [k for k in req.ground_truth_events if k not in INFRACTIONS]
    if unknown:
        return JSONResponse(status_code=422, content={"detail": f"infrações desconhecidas: {unknown}"})
    entry = {**req.model_dump(), "created_at": (old or {}).get("created_at", now), "updated_at": now}
    entries = save_ground_truth(entry)
    return {"status": "saved", "entry": entry, "counting": counting_report(entries, offline_vehicle_counts())}
