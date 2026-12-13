"""
test_sets.py — Conjuntos de teste por contexto, montados a partir da validação.

Na validação rápida, uma detecção pode ser salva num contexto (ex.: "noite",
"garupa sem capacete"). O conjunto fica em TEST_SETS_DIR/<contexto>/<modelo>/ no
formato YOLO (images/, labels/, data.yaml) para rodar `yolo val` depois:

  - imagem: a original sem anotações (<id>_orig.jpg); sem ela, o snapshot anotado
    (marcado em meta.jsonl como "com_anotacoes");
  - rótulo: o gabarito do dataset quando existe (<id>_gt.txt); senão, a detecção
    validada como correta, ou a caixa/classe corrigida na validação. Detecções
    pendentes, ou incorretas sem correção, não viram rótulo.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from api.model_metrics import get_db, model_of
from core.settings import settings
from infrastructure.database.models import DetectionModel
from infrastructure.storage.frame_storage import gt_label_path_for, original_path_for

router = APIRouter(prefix="/api")

# Classes de cada família (mesma ordem dos modelos/datasets)
FAMILY_CLASSES = {
    "helmet": ["BikesHelmets", "BikesNoHelmets"],
    "seatbelt": ["person_without_seatbelt", "person_with_seatbelt"],
    "coco": ["car", "motorcycle", "bus", "truck", "bicycle", "person"],
}
FAMILY_CLASSES["wrong_way"] = FAMILY_CLASSES["coco"]
FAMILY_CLASSES["zone_rules"] = FAMILY_CLASSES["coco"]
_LABEL_ALIASES = {
    "helmet_violation": "BikesNoHelmets", "no_helmet": "BikesNoHelmets", "helmet": "BikesHelmets",
    "seatbelt_violation": "person_without_seatbelt", "seatbelt_ok": "person_with_seatbelt",
}


class TestSetRequest(BaseModel):
    context: str


def slugify(text: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower().strip()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")[:60]


def _correction(det_id: str) -> dict:
    base = Path(settings._REPO_ROOT) / "models_local" / "validation"
    for path in glob.glob(str(base / "*" / "*" / f"{det_id}.json")):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def yolo_line(class_id: int, bbox) -> str:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return f"{class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def label_line_for(det, family: str) -> tuple[str | None, str]:
    """(linha YOLO ou None, motivo) para uma detecção validada."""
    names = FAMILY_CLASSES[family]
    corr = _correction(det.id)
    if det.is_correct is None:
        return None, "pendente: valide antes (ou use uma imagem de dataset com gabarito)"
    if det.is_correct is False and not (corr.get("corrected_bbox") or corr.get("corrected_label")):
        return None, "marcada como incorreta sem correção: não há rótulo confiável"
    label = corr.get("corrected_label") or det.label
    label = _LABEL_ALIASES.get(label, label)
    bbox = corr.get("corrected_bbox") or det.bbox
    if label not in names or not bbox or len(bbox) != 4:
        return None, f"classe '{label}' não pertence ao modelo {family}"
    return yolo_line(names.index(label), bbox), "validação"


def save_to_test_set(det, context: str, root: Path) -> dict:
    if not det.frame_path or not os.path.exists(det.frame_path):
        raise FileNotFoundError("detecção sem imagem salva")
    slug = slugify(context)
    if not slug:
        raise ValueError("contexto vazio")
    family = model_of(det.source_model, det.category, det.label)
    if family not in FAMILY_CLASSES:      # ex.: celular — não há base rotulada nem classes para o gabarito
        raise ValueError(f"Ainda não há conjunto de teste para este tipo de detecção ({family}).")
    out = root / slug / family
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    stem = Path(det.frame_path).stem                          # uma imagem pode ter várias detecções
    orig = original_path_for(det.frame_path)
    src, annotated = (orig, False) if os.path.exists(orig) else (det.frame_path, True)
    img_dst = out / "images" / f"{stem}.jpg"
    if not img_dst.exists():
        shutil.copyfile(src, img_dst)

    lbl_dst = out / "labels" / f"{stem}.txt"
    gt = gt_label_path_for(det.frame_path)
    if os.path.exists(gt):
        shutil.copyfile(gt, lbl_dst)
        source = "gabarito do dataset"
    else:
        line, source = label_line_for(det, family)
        if line is None:
            if not lbl_dst.exists():
                img_dst.unlink(missing_ok=True)
            raise ValueError(source)
        lines = lbl_dst.read_text(encoding="utf-8").splitlines() if lbl_dst.exists() else []
        if line not in lines:
            lines.append(line)
        lbl_dst.write_text("\n".join(lines) + "\n", encoding="utf-8")

    names = FAMILY_CLASSES[family]
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images\nval: images\nnc: {len(names)}\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)), encoding="utf-8")
    with open(out / "meta.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "detection_id": det.id, "image": img_dst.name, "context": context, "family": family,
            "camera_id": det.camera_id, "label": det.label, "category": det.category,
            "is_correct": det.is_correct, "label_source": source, "com_anotacoes": annotated,
            "saved_at": datetime.utcnow().isoformat(),
        }, ensure_ascii=False) + "\n")
    return {"context": slug, "family": family, "dir": str(out), "image": img_dst.name,
            "label_source": source, "com_anotacoes": annotated,
            "images": len(list((out / "images").glob("*.jpg")))}


@router.post("/detections/{detection_id}/testset")
def add_to_test_set(detection_id: str, req: TestSetRequest, db: Session = Depends(get_db)):
    det = db.query(DetectionModel).filter(DetectionModel.id == detection_id).first()
    if det is None:
        return JSONResponse(status_code=404, content={"detail": "Detecção não encontrada."})
    try:
        return {"status": "saved", **save_to_test_set(det, req.context, Path(settings.TEST_SETS_DIR))}
    except (ValueError, FileNotFoundError) as e:
        return JSONResponse(status_code=422, content={"detail": str(e)})


@router.get("/testsets")
def list_test_sets():
    root = Path(settings.TEST_SETS_DIR)
    out = []
    if root.is_dir():
        for ctx in sorted(p for p in root.iterdir() if p.is_dir()):
            fams = {f.name: len(list((f / "images").glob("*.jpg"))) for f in ctx.iterdir() if (f / "images").is_dir()}
            out.append({"context": ctx.name, "families": fams, "images": sum(fams.values())})
    return {"root": str(root), "test_sets": out}
