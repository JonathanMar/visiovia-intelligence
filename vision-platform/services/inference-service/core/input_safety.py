"""Validação de textos livres que acabam no banco e são exibidos no painel.

Defesa em profundidade contra XSS armazenado: o painel também escapa na exibição,
mas valores com marcação HTML não têm uso legítimo nestes campos.
"""

from __future__ import annotations

import re
from typing import Optional

from fastapi import HTTPException

_FORBIDDEN = re.compile(r"[<>\"'`&\\\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]")
_LABEL = re.compile(r"^[A-Za-z0-9_ .\-]{1,60}$")


def clean_text(value: Optional[str], field: str, max_len: int = 120) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    if len(value) > max_len or _FORBIDDEN.search(value):
        raise HTTPException(status_code=422, detail=f"Valor inválido em '{field}': use até {max_len} "
                                                    "caracteres, sem < > \" ' ` & \\ ou caracteres de controle.")
    return value


def clean_label(value: Optional[str], field: str) -> Optional[str]:
    if value is None or value.strip() == "":
        return None
    value = value.strip()
    if not _LABEL.match(value):
        raise HTTPException(status_code=422, detail=f"Valor inválido em '{field}': use letras, números, "
                                                    "espaço, _ . ou - (até 60).")
    return value
