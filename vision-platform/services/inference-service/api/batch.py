"""
batch.py — Processamento em lote de imagens para montar a fila de validação.

Fontes:
  - uma pasta no computador onde o servidor roda (caminho digitado), ou
  - um dos conjuntos de validação/teste dos datasets rotulados (presets).
A seleção de pasta pelo navegador usa /api/upload/image arquivo por arquivo (no front).

Cada imagem passa pelo pipeline completo (COCO + capacete + cinto). O snapshot anotado,
a imagem original e, nos datasets, o rótulo YOLO original (gabarito) ficam salvos
para a validação e para montar conjuntos de teste por contexto.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api.upload import IMAGE_EXTS, process_image_frame
from core.settings import settings
from core.input_safety import clean_text

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/batch")

_REPO = Path(settings._REPO_ROOT)


def _presets() -> dict:
    """Conjuntos rotulados conhecidos: imagens, rótulos e aviso sobre vazamento."""
    h = Path(settings.HELMET_DATASET_DIR)
    s_old = Path(settings.SEATBELT_DATASET_DIR)
    s_clean = Path(settings.SEATBELT_CLEAN_DATASET_DIR)
    return {
        "capacete_teste_limpo": {
            "nome": "Capacete — teste limpo (fotos fora do treino)", "modelo": "helmet",
            "images": h / "images" / "test", "labels": h / "labels" / "test",
            "lista": _REPO / "validacao" / "capacete_teste_limpo_181.txt",
            "aviso": None,
        },
        "capacete_validacao": {
            "nome": "Capacete — validação do dataset", "modelo": "helmet",
            "images": h / "images" / "valid", "labels": h / "labels" / "valid",
            "aviso": "Usado para escolher a melhor época do treino: a precisão tende a ficar otimista.",
        },
        "capacete_teste": {
            "nome": "Capacete — teste completo do dataset", "modelo": "helmet",
            "images": h / "images" / "test", "labels": h / "labels" / "test",
            "aviso": "Contém cópias aumentadas de fotos do treino: use o 'teste limpo' para números do TCC.",
        },
        "cinto_ineditas_v1": {
            "nome": "Cinto — 57 fotos nunca vistas pelo modelo em uso (v1.0.0)", "modelo": "seatbelt",
            "images": s_old / "test" / "images", "labels": s_old / "test" / "labels",
            "lista": _REPO / "validacao" / "cinto_v1_ineditas_57.txt",
            "aviso": None,
        },
        "cinto_validacao": {
            "nome": "Cinto — validação (divisão limpa)", "modelo": "seatbelt",
            "images": s_clean / "valid" / "images", "labels": s_clean / "valid" / "labels",
            "aviso": "O modelo em uso (v1.0.0) foi treinado na divisão antiga e viu a maioria destas fotos.",
        },
        "cinto_teste": {
            "nome": "Cinto — teste (divisão limpa)", "modelo": "seatbelt",
            "images": s_clean / "test" / "images", "labels": s_clean / "test" / "labels",
            "aviso": "O modelo em uso (v1.0.0) viu ~89% destas fotos no treino: use as '57 inéditas' para números do TCC.",
        },
    }


def _list_images(folder: Path, recursive: bool = True, names_file: Optional[Path] = None) -> list[Path]:
    if names_file is not None:
        names = [n.strip() for n in names_file.read_text(encoding="utf-8").splitlines() if n.strip()]
        return [folder / n for n in names if (folder / n).is_file()]
    it = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _label_for(img: Path, labels_dir: Optional[Path]) -> Optional[Path]:
    """Rótulo YOLO (gabarito): pasta de labels do preset, ou .txt irmão, ou ../labels/."""
    candidates = []
    if labels_dir is not None:
        candidates.append(labels_dir / (img.stem + ".txt"))
    candidates += [img.with_suffix(".txt"), img.parent.parent / "labels" / (img.stem + ".txt")]
    return next((c for c in candidates if c.is_file()), None)


_job_lock = threading.Lock()
_job: dict = {"running": False}


def _run(files: list[Path], labels_dir: Optional[Path], camera_id: str, only_specialists: bool):
    stats = {"done": 0, "with_detections": 0, "saved_detections": 0, "errors": 0}
    for img in files:
        with _job_lock:
            if _job.get("cancel"):
                break
            _job["current"] = img.name
        try:
            frame = cv2.imread(str(img))
            if frame is None:
                raise ValueError("imagem ilegível")
            gt = _label_for(img, labels_dir)
            r = process_image_frame(frame, camera_id, save_frames=True, full_pipeline=True, phone=False,
                                    only_specialists=only_specialists,
                                    gt_label_src=str(gt) if gt else None, with_preview=False)
            stats["saved_detections"] += r["saved_count"]
            stats["with_detections"] += 1 if r["saved_count"] else 0
        except Exception as e:
            stats["errors"] += 1
            logger.warning("[BATCH] %s: %s", img, e)
        stats["done"] += 1
        with _job_lock:
            _job.update(stats)
    with _job_lock:
        _job.update(stats, running=False, finished_at=time.time(), current=None)
    logger.info("[BATCH] %s concluído: %s", camera_id, stats)


class BatchRequest(BaseModel):
    preset: Optional[str] = None          # chave de /api/batch/presets
    folder: Optional[str] = None          # pasta no computador do servidor
    recursive: bool = True
    only_specialists: bool = True         # grava só capacete/cinto (fila de infrações)
    limit: Optional[int] = None
    camera_id: Optional[str] = None


@router.get("/presets")
def list_presets():
    out = []
    for key, p in _presets().items():
        ok = p["images"].is_dir() and (p.get("lista") is None or p["lista"].is_file())
        n = len(_list_images(p["images"], False, p.get("lista"))) if ok else 0
        out.append({"key": key, "nome": p["nome"], "modelo": p["modelo"], "imagens": n,
                    "disponivel": ok and n > 0, "aviso": p["aviso"]})
    return {"presets": out}


def _allowed_roots() -> list[Path]:
    roots = [settings._REPO_ROOT, settings.HELMET_DATASET_DIR, settings.SEATBELT_DATASET_DIR,
             settings.SEATBELT_CLEAN_DATASET_DIR, settings.VIDEOS_DIR]
    roots += [r for r in settings.BATCH_ALLOWED_DIRS.split(",") if r.strip()]
    return [Path(r.strip()).expanduser().resolve() for r in roots]


def _folder_allowed(folder: Path) -> bool:
    """Só pastas do projeto, dos datasets ou listadas em BATCH_ALLOWED_DIRS (o painel é público)."""
    real = folder.resolve()
    return any(real == root or real.is_relative_to(root) for root in _allowed_roots())


@router.post("/start")
def start_batch(req: BatchRequest):
    req.camera_id = clean_text(req.camera_id, "camera_id", 100) or None
    if req.preset:
        p = _presets().get(req.preset)
        if p is None:
            return JSONResponse(status_code=404, content={"detail": f"Conjunto desconhecido: {req.preset}"})
        if not p["images"].is_dir():
            return JSONResponse(status_code=404, content={"detail": f"Pasta do conjunto não encontrada: {req.preset}"})
        files = _list_images(p["images"], False, p.get("lista"))
        labels_dir, camera_id = p["labels"], req.camera_id or f"lote:{req.preset}"
    elif req.folder:
        folder = Path(req.folder).expanduser()
        if not _folder_allowed(folder) or not folder.is_dir():
            return JSONResponse(status_code=404, content={
                "detail": "Pasta não encontrada ou fora das pastas permitidas (projeto, datasets "
                          "ou BATCH_ALLOWED_DIRS)."})
        files = _list_images(folder, req.recursive)
        safe_name = clean_text(folder.name.replace("&", "e"), "pasta", 100) if folder.name else "pasta"
        labels_dir, camera_id = None, req.camera_id or f"lote:{safe_name}"
    else:
        return JSONResponse(status_code=422, content={"detail": "Informe 'preset' ou 'folder'."})
    if req.limit:
        files = files[: max(0, req.limit)]
    if not files:
        return JSONResponse(status_code=404, content={"detail": "Nenhuma imagem encontrada."})

    with _job_lock:
        if _job.get("running"):
            return JSONResponse(status_code=409, content={"detail": "Já existe um lote em andamento."})
        _job.clear()
        _job.update({"running": True, "cancel": False, "camera_id": camera_id, "total": len(files),
                     "done": 0, "with_detections": 0, "saved_detections": 0, "errors": 0,
                     "started_at": time.time(), "current": None, "only_specialists": req.only_specialists})
    threading.Thread(target=_run, args=(files, labels_dir, camera_id, req.only_specialists),
                     daemon=True, name="batch-images").start()
    return {"status": "started", "camera_id": camera_id, "total": len(files)}


@router.get("/status")
def batch_status():
    with _job_lock:
        return {k: v for k, v in _job.items() if k != "cancel"}


@router.post("/cancel")
def cancel_batch():
    with _job_lock:
        if not _job.get("running"):
            return {"status": "not_running"}
        _job["cancel"] = True
    return {"status": "cancelling"}
