"""
model_metrics.py — Desempenho de cada modelo para os resultados do TCC.

Duas fontes, lado a lado:
  1. Validação em campo: as respostas "correto/incorreto" dadas no dashboard. Mede a
     PRECISÃO das detecções (de tudo que o modelo apontou, quanto estava certo), com
     intervalo de confiança de Wilson (95%). Não mede o que o modelo deixou de ver
     (recall): isso vem do gabarito por vídeo (planilha de validação).
  2. Teste offline: métricas dos modelos em imagens rotuladas que eles não viram no
     treino (medidas fora do dashboard; ver OFFLINE_METRICS).
"""

from __future__ import annotations

import csv
import io
from typing import Iterable, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from domain.evaluation import wilson_interval as _wilson
from infrastructure.database.database import SessionLocal
from infrastructure.database.models import DetectionModel

from domain.zone_rules import ZONE_CATEGORIES
from infrastructure.detectors.plugins import PLUGIN_PREFIX, get_plugins


def _plugin_display(category: str) -> str:
    for p in get_plugins():
        for c in p.spec.classes:
            if c.category == category:
                return c.display or c.label
    return category

router = APIRouter(prefix="/api")

# Ordem de exibição e nomes
MODELS = {
    "coco": "Detector de veículos, motos e pessoas (YOLOv8n COCO)",
    "helmet": "Capacete (YOLO11s, helmet.onnx)",
    "seatbelt": "Cinto de segurança (YOLOv8n, seatbelt.onnx v1.0.0)",
    "wrong_way": "Contramão (regra da linha virtual + rastreador)",
    "zone_rules": "Regras de zona, linhas de regra e lotação (geometria + rastreador, sem modelo novo)",
    "phone": "Celular ao volante (experimental: para-brisa + lado do motorista, detector trocável)",
}

CATEGORY_NAMES = {
    "vehicle": "veículo", "motorcycle": "moto", "person": "pessoa",
    "helmet_violation": "sem capacete", "helmet_ok": "com capacete",
    "seatbelt_violation": "sem cinto", "seatbelt_ok": "com cinto",
    "wrong_way_violation": "contramão", "speed_violation": "excesso de velocidade",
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
}

# Métricas medidas fora do dashboard, em imagens que o modelo não viu no treino.
OFFLINE_METRICS = {
    "coco": {
        "conjunto": "COCO val2017 (métrica oficial Ultralytics do yolov8n)",
        "imagens": 5000, "precision": None, "recall": None, "map50": None, "map50_95": 0.373,
        "fonte": "docs.ultralytics.com (modelo pré-treinado, sem treino próprio)",
    },
    "helmet": {
        "conjunto": "teste limpo do helmet-detect (fotos fora do treino/validação)",
        "imagens": 181, "precision": 0.724, "recall": 0.620, "map50": 0.663, "map50_95": 0.348,
        "por_classe_map50": {"com capacete": 0.483, "sem capacete": 0.842},
        "fonte": "ultralytics val em models_local/helmet.onnx (2026-12-07)",
    },
    "seatbelt": {
        "conjunto": "47 fotos sem cópia no treino (57 originais menos 10 cópias achadas por dHash)",
        "imagens": 47, "precision": 0.782, "recall": 0.667, "map50": 0.735, "map50_95": 0.404,
        "por_classe_map50": {"sem cinto": 0.809, "com cinto": 0.662},
        "fonte": "validacao/modelos/cinto_47.json, seatbelt.onnx v1.0.0 (2026-12-09)",
    },
    "wrong_way": None,   # regra geométrica: só validação em campo
    "zone_rules": None,  # idem
    "phone": None,       # sem base de teste com vista externa: ver docs/CELULAR_AO_VOLANTE.md
}

MIN_RELIABLE_N = 30


def model_of(source_model: Optional[str], category: Optional[str], label: Optional[str]) -> str:
    """Qual modelo produziu o registro."""
    src, cat, lab = source_model or "", category or "", label or ""
    if src == "line-wrong-way" or cat == "wrong_way_violation":
        return "wrong_way"
    if src == "zone-rules" or cat in ZONE_CATEGORIES:
        return "zone_rules"
    if src.startswith("helmet") or cat == "helmet_violation" or lab in ("BikesHelmets", "BikesNoHelmets"):
        return "helmet"
    if src.startswith("seatbelt") or cat in ("seatbelt_violation", "seatbelt_ok"):
        return "seatbelt"
    if src.startswith("phone") or cat == "phone_violation":
        return "phone"
    if src.startswith(PLUGIN_PREFIX):
        return src                     # modelo extra: "plugin:<nome>"
    return "coco"


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[Optional[float], Optional[float]]:
    """Intervalo de confiança de Wilson para uma proporção (em %, 1 casa). Usa domain.evaluation."""
    lo, hi = _wilson(correct, n, z)
    if lo is None:
        return None, None
    return round(100 * lo, 1), round(100 * hi, 1)


def _cell(correct: int, incorrect: int, pending: int) -> dict:
    n = correct + incorrect
    lo, hi = wilson_interval(correct, n)
    return {
        "validated": n, "correct": correct, "incorrect": incorrect, "pending": pending,
        "precision_pct": round(100 * correct / n, 1) if n else None,
        "ci95_low": lo, "ci95_high": hi,
        "reliable": n >= MIN_RELIABLE_N,
    }


def summarize_validations(rows: Iterable[tuple]) -> list[dict]:
    """
    rows: (source_model, category, label, is_correct, count).
    Devolve um item por modelo, com o total e a quebra por categoria.
    """
    acc: dict = {}
    for src, cat, lab, is_correct, cnt in rows:
        m = model_of(src, cat, lab)
        c = "helmet_ok" if (m == "helmet" and lab == "BikesHelmets") else (cat or "other")
        for key in ((m, None), (m, c)):
            slot = acc.setdefault(key, [0, 0, 0])
            slot[0 if is_correct is True else 1 if is_correct is False else 2] += cnt
    out = []
    names = dict(MODELS)
    for p in get_plugins():          # modelos extras (models_local/plugins.json)
        names.setdefault(p.source, f"{p.spec.title} (modelo extra)")
    for m in sorted({mm for mm, _ in acc} - set(names)):   # extra que gravou e depois saiu do JSON
        if m.startswith(PLUGIN_PREFIX):
            names[m] = f"{m[len(PLUGIN_PREFIX):]} (modelo extra, fora do plugins.json)"
    for m, name in names.items():
        total = acc.get((m, None), [0, 0, 0])
        classes = [
            {"category": c, "name": CATEGORY_NAMES.get(c) or _plugin_display(c), **_cell(*v)}
            for (mm, c), v in sorted(acc.items(), key=lambda kv: str(kv[0][1])) if mm == m and c is not None
        ]
        out.append({"model": m, "name": name, **_cell(*total), "by_category": classes,
                    "offline": OFFLINE_METRICS.get(m)})
    return out


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/validation/models")
def validation_by_model(camera_id: Optional[str] = Query(default=None), format: str = "json",
                        db: Session = Depends(get_db)):
    """Precisão de cada modelo segundo a validação humana (+ métricas do teste offline)."""
    q = db.query(DetectionModel.source_model, DetectionModel.category, DetectionModel.label,
                 DetectionModel.is_correct, func.count(DetectionModel.id))
    if camera_id:
        q = q.filter(DetectionModel.camera_id == camera_id)
    rows = q.group_by(DetectionModel.source_model, DetectionModel.category, DetectionModel.label,
                      DetectionModel.is_correct).all()
    models = summarize_validations(rows)

    if format == "csv":
        buf = io.StringIO()
        wr = csv.writer(buf)
        wr.writerow(["modelo", "categoria", "validadas", "corretas", "incorretas", "pendentes",
                     "precisao_pct", "ic95_inf", "ic95_sup", "amostra_suficiente",
                     "offline_conjunto", "offline_imagens", "offline_precision", "offline_recall",
                     "offline_map50", "offline_map50_95"])
        for m in models:
            off = m["offline"] or {}
            for cell, cat in [(m, "(total)")] + [(c, c["name"]) for c in m["by_category"]]:
                wr.writerow([m["name"], cat, cell["validated"], cell["correct"], cell["incorrect"], cell["pending"],
                             cell["precision_pct"], cell["ci95_low"], cell["ci95_high"],
                             "sim" if cell["reliable"] else "não",
                             off.get("conjunto", "") if cat == "(total)" else "",
                             off.get("imagens", "") if cat == "(total)" else "",
                             off.get("precision", "") if cat == "(total)" else "",
                             off.get("recall", "") if cat == "(total)" else "",
                             off.get("map50", "") if cat == "(total)" else "",
                             off.get("map50_95", "") if cat == "(total)" else ""])
        return Response(buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="desempenho_modelos.csv"'})

    return {
        "camera_id": camera_id,
        "models": models,
        "min_reliable_n": MIN_RELIABLE_N,
        "note": ("Precisão = corretas / validadas (das detecções que o modelo apontou, quantas estavam certas), "
                 "com intervalo de confiança de Wilson 95%. Não mede objetos que o modelo deixou de detectar "
                 "(recall); para isso use o gabarito por vídeo."),
    }


BUILTIN_FILES = {
    "coco": ("COCO_MODEL_PATH", True),
    "helmet": ("MODEL_PATH", True),
    "seatbelt": ("SEATBELT_MODEL_PATH", True),
    "phone": ("VIDEO_PHONE_MODEL_PATH", False),   # opcional: sem ele, o celular em vídeo fica desligado
}


@router.get("/models")
def list_models():
    """Modelos do sistema e modelos extras (plugins), com o motivo quando um extra não carregou.

    Só nomes de arquivo saem daqui, nunca o caminho no servidor.
    """
    from pathlib import Path

    from core.settings import settings

    builtin = []
    for key, (attr, required) in BUILTIN_FILES.items():
        path = Path(getattr(settings, attr, "") or "")
        builtin.append({"name": key, "title": MODELS.get(key, key), "file": path.name,
                        "present": path.is_file(), "required": required})
    return {
        "builtin": builtin,
        "plugins": [p.describe() for p in get_plugins()],
        "plugins_file": Path(settings.PLUGINS_PATH).name,
        "docs": "docs/NOVOS_MODELOS.md",
    }
