"""
plugins.py — Modelos extras (plugáveis), adicionados sem mudar o código.

Um modelo novo (por exemplo, um detector de placas de trânsito de outro TCC) entra assim:

  1. Exporte o modelo YOLO para ONNX no formato Ultralytics (saída ``[1, 4 + nc, N]``):
       yolo export model=best.pt format=onnx imgsz=640
  2. Copie o ``.onnx`` para ``models_local/``.
  3. Descreva-o em ``models_local/plugins.json`` (modelo: ``models_local/plugins.example.json``).
  4. Reinicie o serviço. ``GET /api/models`` mostra se ele carregou.

Cada detecção do modelo extra vai para o banco com ``source_model = "plugin:<nome>"`` e a
categoria definida no JSON. Categoria terminada em ``_violation`` é tratada como suspeita de
infração: entra na fila de validação humana, como as demais. As outras categorias (por
exemplo, ``traffic_sign_stop``) ficam como objetos detectados, que regras futuras podem usar.

Onde os modelos extras rodam: no envio de imagens, nos lotes e nos vídeos enviados (a mesma
chamada ``analyze_image`` dos especialistas de capacete e cinto). No vídeo, só as categorias de
infração são gravadas, uma vez por ocorrência. O ao vivo (``api/live.py``) não chama os extras;
ver docs/NOVOS_MODELOS.md, seção "Ao vivo".

Um erro no JSON ou um ``.onnx`` ausente nunca derruba o serviço: o modelo fica desativado e o
motivo aparece em ``GET /api/models`` e no log.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from core.settings import settings
from domain.zone_rules import ZONE_CATEGORIES

logger = logging.getLogger(__name__)

PLUGIN_PREFIX = "plugin:"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
CATEGORY_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")

# Nomes e categorias que já pertencem ao sistema: um extra não pode reaproveitá-los, senão as
# métricas por modelo e os filtros do painel misturariam dois modelos diferentes.
RESERVED_NAMES = {"coco", "helmet", "seatbelt", "phone", "phone_still", "wrong_way", "zone_rules", "road"}
RESERVED_CATEGORIES = {
    "vehicle", "motorcycle", "person", "animal", "other",
    "helmet_violation", "helmet_ok", "seatbelt_violation", "seatbelt_ok",
    "speed_violation", "wrong_way_violation", "phone_violation",
    *ZONE_CATEGORIES,
}

Region = Literal["full", "vehicles", "motorcycles", "persons"]
VEHICLE_LABELS = {"car", "truck", "bus"}


class PluginClass(BaseModel):
    label: str = Field(min_length=1, max_length=64)          # nome da classe no treino
    category: str                                            # categoria gravada no banco
    display: Optional[str] = Field(default=None, max_length=60)   # texto no painel (pt-BR)

    @field_validator("category")
    @classmethod
    def _category_ok(cls, v: str) -> str:
        if not CATEGORY_RE.match(v):
            raise ValueError("categoria deve ter só letras minúsculas, dígitos e _ (ex.: traffic_sign_stop)")
        if v in RESERVED_CATEGORIES:
            raise ValueError(f"categoria '{v}' já é usada pelo sistema; escolha outra")
        return v

    @property
    def is_violation(self) -> bool:
        return self.category.endswith("_violation")


class PluginSpec(BaseModel):
    name: str
    title: str = Field(min_length=1, max_length=80)
    file: str = Field(min_length=1)
    classes: list[PluginClass] = Field(min_length=1, max_length=1000)   # posição na lista = class_id
    conf: float = Field(default=0.40, gt=0.0, lt=1.0)
    input_size: int = Field(default=640, ge=32, le=2048)
    regions: list[Region] = Field(default_factory=lambda: ["full"], min_length=1)
    video: bool = True        # roda também nos vídeos enviados (custo: uma inferência por região e quadro)
    enabled: bool = True

    @field_validator("name")
    @classmethod
    def _name_ok(cls, v: str) -> str:
        if not NAME_RE.match(v):
            raise ValueError("nome deve ter de 2 a 32 caracteres: letras minúsculas, dígitos e _")
        if v in RESERVED_NAMES:
            raise ValueError(f"nome '{v}' já é usado por um modelo do sistema")
        return v

    @field_validator("input_size")
    @classmethod
    def _multiple_of_32(cls, v: int) -> int:
        if v % 32:
            raise ValueError("input_size deve ser múltiplo de 32 (o imgsz do export)")
        return v

    @model_validator(mode="after")
    def _unique_categories_per_label(self) -> "PluginSpec":
        labels = [c.label for c in self.classes]
        if len(labels) != len(set(labels)):
            raise ValueError("há classes repetidas em 'classes'")
        return self


class PluginsFile(BaseModel):
    models: list[PluginSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_names(self) -> "PluginsFile":
        names = [m.name for m in self.models]
        if len(names) != len(set(names)):
            raise ValueError("há nomes de modelo repetidos")
        cats: dict[str, str] = {}
        for m in self.models:
            for c in m.classes:
                if cats.setdefault(c.category, m.name) != m.name:
                    raise ValueError(f"a categoria '{c.category}' aparece em dois modelos")
        return self


class LoadedPlugin:
    """Um modelo extra pronto para rodar (ou desativado, com o motivo em ``error``)."""

    def __init__(self, spec: PluginSpec, model=None, error: Optional[str] = None):
        self.spec = spec
        self.model = model          # SpecialistModel ou None
        self.error = error

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def source(self) -> str:
        return PLUGIN_PREFIX + self.spec.name

    @property
    def enabled(self) -> bool:
        return self.model is not None and self.model.enabled

    def describe(self) -> dict:
        return {
            "name": self.name,
            "source_model": self.source,
            "title": self.spec.title,
            "file": Path(self.spec.file).name,      # só o nome: o caminho do servidor não sai na API
            "enabled": self.enabled,
            "error": self.error,
            "regions": list(self.spec.regions),
            "video": self.spec.video,
            "conf": self.spec.conf,
            "input_size": self.spec.input_size,
            "classes": [{"label": c.label, "category": c.category, "display": c.display or c.label,
                         "violation": c.is_violation} for c in self.spec.classes],
        }


def _resolve(file: str, base: Path) -> Path:
    p = Path(file).expanduser()
    return p if p.is_absolute() else (base / p)


def _output_channels_ok(model, n_classes: int) -> Optional[str]:
    """Confere o formato da saída do ONNX quando ele é fixo (dimensão inteira)."""
    try:
        shape = model.detector.session.get_outputs()[0].shape
    except Exception:
        return None
    if len(shape) == 3 and isinstance(shape[1], int) and shape[1] != 4 + n_classes:
        return (f"o ONNX tem {shape[1] - 4} classes na saída, mas o JSON lista {n_classes}; "
                "confira a lista 'classes' (mesma ordem do treino)")
    return None


def load_plugins(path: Optional[str] = None, detector_factory=None) -> list[LoadedPlugin]:
    """Lê o JSON e carrega cada modelo. Nunca levanta exceção: erros viram ``error``."""
    from infrastructure.detectors.specialists import SpecialistModel

    cfg = Path(path or settings.PLUGINS_PATH)
    if not cfg.is_file():
        return []
    try:
        data = PluginsFile.model_validate(json.loads(cfg.read_text(encoding="utf-8")))
    except (OSError, ValueError, ValidationError) as e:
        logger.error("[plugins] %s inválido; nenhum modelo extra carregado: %s", cfg, e)
        return []

    out: list[LoadedPlugin] = []
    for spec in data.models:
        if not spec.enabled:
            out.append(LoadedPlugin(spec, error="desativado no JSON (enabled=false)"))
            continue
        model_path = _resolve(spec.file, cfg.parent)
        if not model_path.is_file():
            out.append(LoadedPlugin(spec, error=f"arquivo não encontrado: {model_path.name}"))
            logger.warning("[plugins] %s: arquivo não encontrado (%s)", spec.name, model_path)
            continue
        classes = {i: (c.label, c.category) for i, c in enumerate(spec.classes)}
        detector = detector_factory(spec, str(model_path)) if detector_factory else None
        model = SpecialistModel(spec.name, str(model_path), classes, spec.conf, detector=detector,
                                input_size=spec.input_size, source=PLUGIN_PREFIX + spec.name)
        if not model.enabled:
            out.append(LoadedPlugin(spec, error="o ONNX não carregou (veja o log do serviço)"))
            continue
        problem = _output_channels_ok(model, len(spec.classes))
        if problem:
            logger.error("[plugins] %s: %s", spec.name, problem)
            out.append(LoadedPlugin(spec, error=problem))
            continue
        logger.info("[plugins] %s carregado (%s, %d classes)", spec.name, model_path.name, len(spec.classes))
        out.append(LoadedPlugin(spec, model=model))
    return out


_lock = threading.Lock()
_cache: Optional[list[LoadedPlugin]] = None


def get_plugins() -> list[LoadedPlugin]:
    """Modelos extras do processo (carregados uma vez)."""
    global _cache
    with _lock:
        if _cache is None:
            _cache = load_plugins()
        return _cache


def reset_plugins_cache() -> None:
    """Para testes (e para recarregar após editar o JSON sem reiniciar, se um dia for preciso)."""
    global _cache
    with _lock:
        _cache = None


def is_plugin_source(source_model: Optional[str]) -> bool:
    return bool(source_model) and source_model.startswith(PLUGIN_PREFIX)


MAX_REGIONS = 12


def plugin_regions(spec: PluginSpec, coco_dets: list[dict], W: int, H: int) -> tuple[bool, list[list[float]]]:
    """(roda na imagem inteira?, recortes) segundo ``regions``."""
    from infrastructure.detectors.specialists import rider_box, vehicle_box

    def big(b, min_px):
        return (b[2] - b[0]) * W >= min_px and (b[3] - b[1]) * H >= min_px

    regions: list[list[float]] = []
    if "vehicles" in spec.regions:
        regions += [vehicle_box(d["bbox"]) for d in coco_dets if d.get("label") in VEHICLE_LABELS and big(d["bbox"], 64)]
    if "motorcycles" in spec.regions:
        regions += [rider_box(d["bbox"]) for d in coco_dets if d.get("label") == "motorcycle" and big(d["bbox"], 24)]
    if "persons" in spec.regions:
        regions += [d["bbox"] for d in coco_dets if d.get("label") == "person" and big(d["bbox"], 32)]
    # Teto de recortes por modelo: uma foto lotada não multiplica o custo sem limite (os maiores primeiro).
    regions.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return "full" in spec.regions, regions[:MAX_REGIONS]


def run_plugins(frame: np.ndarray, coco_dets: list[dict], plugins: Optional[list[LoadedPlugin]] = None,
                video: bool = False) -> tuple[list[dict], dict]:
    """Roda os modelos extras numa imagem. Devolve (detecções, {nome: ativo?})."""
    plugins = get_plugins() if plugins is None else plugins
    H, W = frame.shape[:2]
    dets: list[dict] = []
    status: dict = {}
    for p in plugins:
        status[p.name] = p.enabled
        if not p.enabled or (video and not p.spec.video):
            continue
        full, regions = plugin_regions(p.spec, coco_dets, W, H)
        try:
            found = p.model.detect(frame, regions, full_frame=full)
        except Exception as e:      # um extra com defeito não derruba os demais modelos
            logger.warning("[plugins] %s falhou nesta imagem: %s", p.name, e)
            continue
        for d in found:
            d["display"] = p.spec.classes[d["class_id"]].display or d["label"]
        dets += found
    return dets, status
