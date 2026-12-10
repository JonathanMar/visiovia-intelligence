"""stream_ticket.py — Vídeo ao vivo direto pelo túnel, sem passar pela Vercel.

A Vercel (rewrite para o túnel do Tailscale) segura o SSE e entrega ~1 quadro/s, enquanto o
túnel direto entrega ~13 quadros/s. A página continua na Vercel; só o stream vai direto.
Como o cookie de sessão é do domínio da Vercel, a página pede um *ticket*: um apelido da sessão
que só vale para GET /api/live/stream, por tempo limitado. O logout ou a desativação da conta
continuam encerrando o stream (ele confere a sessão a cada 30 s).
"""

from __future__ import annotations

import logging
import re
import secrets
import threading
import time
from collections import OrderedDict
from typing import Optional

from core.settings import settings

STREAM_PATH = "/api/live/stream"
TICKET_TTL_S = 30 * 60           # reconexões dentro disso usam a mesma URL; depois a página pede outro
_MAX_TICKETS = 2000
_MAX_PER_SESSION = 5

_tickets: "OrderedDict[str, tuple[str, float]]" = OrderedDict()
_lock = threading.Lock()


def issue(session_token: str) -> str:
    ticket = secrets.token_urlsafe(24)
    now = time.time()
    with _lock:
        for t in [t for t, (_, exp) in _tickets.items() if exp < now]:      # vencidos primeiro
            del _tickets[t]
        mine = [t for t, (tok, _) in _tickets.items() if tok == session_token]
        for t in mine[:max(0, len(mine) - _MAX_PER_SESSION + 1)]:          # uma sessão não enche a lista
            del _tickets[t]
        _tickets[ticket] = (session_token, now + TICKET_TTL_S)
        while len(_tickets) > _MAX_TICKETS:
            _tickets.popitem(last=False)
    return ticket


_TICKET_RE = re.compile(r"ticket=[^&\s\"]+")


class _RedactTicket(logging.Filter):
    """O log de acesso do uvicorn grava a URL inteira: o ticket sai como ticket=***."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and any(isinstance(a, str) and "ticket=" in a for a in record.args):
            record.args = tuple(_TICKET_RE.sub("ticket=***", a) if isinstance(a, str) else a for a in record.args)
        elif isinstance(record.msg, str) and "ticket=" in record.msg:
            record.msg = _TICKET_RE.sub("ticket=***", record.msg)
        return True


logging.getLogger("uvicorn.access").addFilter(_RedactTicket())


def redeem(ticket: Optional[str]) -> Optional[str]:
    """Token da sessão do ticket (None se não existe ou venceu)."""
    if not ticket:
        return None
    with _lock:
        item = _tickets.get(ticket)
        if item is None:
            return None
        if item[1] < time.time():
            _tickets.pop(ticket, None)
            return None
        return item[0]


def direct_origin(headers: dict) -> Optional[str]:
    """Origem do túnel para o stream direto, ou None (sem proxy na frente: o caminho normal já é direto).

    LIVE_DIRECT_STREAM_ORIGIN: "" = automático (host *.ts.net atrás de proxy), "off" = desligado,
    ou uma origem fixa (https://...).
    """
    cfg = (settings.LIVE_DIRECT_STREAM_ORIGIN or "").strip().rstrip("/")
    if cfg.lower() == "off":
        return None
    host = headers.get("host", "")
    fwd = headers.get("x-forwarded-host", "")
    if not fwd or fwd == host:          # acesso direto: não precisa
        return None
    if cfg:
        return cfg
    if host.endswith(".ts.net") and all(c.isalnum() or c in ".-" for c in host):
        return f"https://{host}"
    return None
