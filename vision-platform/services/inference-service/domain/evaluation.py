"""
evaluation.py — Funções puras de avaliação para o protocolo do TCC.

Sem banco, sem FastAPI e sem estado: tudo aqui recebe números ou listas de dicts e
devolve números ou dicts, para ser testado isoladamente e reutilizado pelos
endpoints de relatório (api/reporting.py) e pelo painel de desempenho por modelo
(api/model_metrics.py).

Definições usadas (ver docs/PROTOCOLO_AVALIACAO_TCC.md):
  - Classe predita: a categoria que o sistema atribuiu ao registro (pred_category).
  - Classe real: a decisão do avaliador humano. Se marcou "correto", a classe real é a
    categoria final do registro; se marcou "incorreto" e trocou a categoria, a classe
    real é a nova categoria; se marcou "incorreto" sem trocar, a classe real é FUNDO
    (não havia objeto/infração daquela classe).
  - Unidade "detection": cada registro validado conta uma vez.
  - Unidade "event": registros do mesmo objeto rastreado (camera_id + track_id +
    classe predita) formam UM evento; o evento é correto se a maioria dos seus
    registros validados for correta (empate = incorreto, decisão conservadora).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable, Optional, Sequence

BACKGROUND = "fundo"        # classe real "nenhum objeto/infração desta classe"
Z95 = 1.959963984540054     # quantil 97,5% da normal padrão


# ── Proporções ──────────────────────────────────────────────────────────────

def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[Optional[float], Optional[float]]:
    """Intervalo de confiança de Wilson (fração 0–1). (None, None) se n = 0."""
    if n <= 0:
        return None, None
    if successes < 0 or successes > n:
        raise ValueError("successes deve estar em [0, n]")
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def safe_ratio(num: float, den: float) -> Optional[float]:
    return num / den if den else None


def precision_recall_f1(tp: int, fp: int, fn: Optional[int] = None) -> dict:
    """
    Precisão, revocação e F1. Sem FN conhecido (fn=None), revocação e F1 ficam
    indefinidos: a validação humana do que o sistema apontou não revela o que ele
    deixou de detectar.
    """
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn) if fn is not None else None
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    p_lo, p_hi = wilson_interval(tp, tp + fp)
    r_lo, r_hi = wilson_interval(tp, tp + fn) if fn is not None else (None, None)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "precision_ci95": [p_lo, p_hi],
        "recall": recall, "recall_ci95": [r_lo, r_hi],
        "f1": f1,
    }


# ── Classe real e matriz de confusão ────────────────────────────────────────

def actual_class(pred: Optional[str], final: Optional[str], is_correct: Optional[bool]) -> Optional[str]:
    """Classe real segundo o avaliador humano. None para registro pendente."""
    if is_correct is None:
        return None
    if is_correct:
        return final or pred
    if final and final != pred:
        return final
    return BACKGROUND


def confusion_matrix(pairs: Iterable[tuple[str, str]], labels: Optional[Sequence[str]] = None) -> dict:
    """
    pairs: (predito, real). Linhas = classe predita, colunas = classe real.
    labels: ordem das classes; as que aparecerem nos pares e não estiverem em
    labels são acrescentadas ao fim (e FUNDO sempre por último nas colunas).
    """
    pairs = list(pairs)
    pred_labels = list(labels or [])
    true_labels = list(labels or [])
    for p, t in pairs:
        if p not in pred_labels:
            pred_labels.append(p)
        if t not in true_labels:
            true_labels.append(t)
    if BACKGROUND in true_labels:
        true_labels.remove(BACKGROUND)
        true_labels.append(BACKGROUND)
    if BACKGROUND in pred_labels:
        pred_labels.remove(BACKGROUND)
    counts = Counter(pairs)
    matrix = [[counts.get((p, t), 0) for t in true_labels] for p in pred_labels]
    return {"rows_predicted": pred_labels, "cols_actual": true_labels, "matrix": matrix,
            "n": sum(counts.values())}


# ── Unidade de análise ──────────────────────────────────────────────────────

def to_units(records: Iterable[dict], by: str = "event") -> list[dict]:
    """
    Converte registros validados em unidades de análise.

    records: dicts com id, camera_id, track_id, pred, final, is_correct.
    by="detection": uma unidade por registro.
    by="event": registros com o mesmo (camera_id, track_id, pred) viram uma unidade;
      registros sem track_id (imagens avulsas) continuam sendo uma unidade cada.
    Cada unidade: {key, camera_id, pred, actual, n_records, correct (bool)}.
    Registros pendentes (is_correct None) são ignorados.
    """
    if by not in ("event", "detection"):
        raise ValueError("by deve ser 'event' ou 'detection'")
    groups: dict = defaultdict(list)
    for r in records:
        if r.get("is_correct") is None:
            continue
        tid = r.get("track_id")
        if by == "event" and tid not in (None, ""):
            key = (r.get("camera_id"), str(tid), r.get("pred"))
        else:
            key = ("registro", r.get("id"))
        groups[key].append(r)
    units = []
    for key, rs in groups.items():
        correct_votes = sum(1 for r in rs if r["is_correct"])
        correct = correct_votes * 2 > len(rs)          # maioria estrita; empate = incorreto
        if correct:
            actual = Counter(actual_class(r.get("pred"), r.get("final"), True)
                             for r in rs if r["is_correct"]).most_common(1)[0][0]
        else:
            actual = Counter(actual_class(r.get("pred"), r.get("final"), False)
                             for r in rs if not r["is_correct"]).most_common(1)[0][0]
        units.append({"key": list(key), "camera_id": rs[0].get("camera_id"), "pred": rs[0].get("pred"), "actual": actual,
                      "n_records": len(rs), "correct": correct})
    return units


def per_class_metrics(units: Iterable[dict], gt_positives: Optional[dict] = None) -> dict:
    """
    Métricas por classe predita a partir das unidades validadas.

    TP = unidades da classe confirmadas; FP = unidades da classe recusadas.
    gt_positives: {classe: nº real de ocorrências no gabarito} (opcional). Quando
    informado, FN = max(gabarito − TP, 0), o que só é válido se TODAS as detecções
    da classe no mesmo escopo estiverem validadas (o relatório sinaliza cobertura).
    """
    gt_positives = gt_positives or {}
    tp, fp = Counter(), Counter()
    for u in units:
        cls = u["pred"]
        if u["correct"] and u["actual"] == cls:
            tp[cls] += 1
        else:
            fp[cls] += 1
    out = {}
    for cls in sorted(set(tp) | set(fp) | set(gt_positives)):
        fn = None
        if cls in gt_positives and gt_positives[cls] is not None:
            fn = max(int(gt_positives[cls]) - tp[cls], 0)
        out[cls] = {"n": tp[cls] + fp[cls], **precision_recall_f1(tp[cls], fp[cls], fn)}
    return out


# ── Contagem e estatística descritiva ───────────────────────────────────────

def count_errors(pairs: Iterable[tuple[str, Optional[float], Optional[float]]]) -> dict:
    """
    pairs: (identificador, contagem do sistema, contagem real). Ignora pares sem um
    dos valores. Devolve erro por item, MAE, erro relativo médio e acerto global
    (1 − Σ|erro| / Σ real), a mesma métrica da Equação 6 da monografia.
    """
    items, abs_sum, real_sum, rel = [], 0.0, 0.0, []
    for ident, system, real in pairs:
        if system is None or real is None:
            continue
        err = float(system) - float(real)
        items.append({"id": ident, "system": system, "ground_truth": real,
                      "error": err, "abs_error": abs(err)})
        abs_sum += abs(err)
        real_sum += float(real)
        if real:
            rel.append(abs(err) / float(real))
    n = len(items)
    return {
        "n": n,
        "items": items,
        "mae": abs_sum / n if n else None,
        "mean_relative_error": sum(rel) / len(rel) if rel else None,
        "global_accuracy": (1 - abs_sum / real_sum) if real_sum else None,
    }


def describe(values: Iterable[float]) -> dict:
    """n, média, mínimo, máximo e percentil 95 (interpolação linear)."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if not n:
        return {"n": 0, "mean": None, "min": None, "max": None, "p95": None}
    pos = 0.95 * (n - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    p95 = vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)
    return {"n": n, "mean": sum(vals) / n, "min": vals[0], "max": vals[-1], "p95": p95}
