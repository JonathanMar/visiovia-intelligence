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
from urllib.parse import urlsplit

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


_tailnet_cache: dict = {"host": None, "at": 0.0, "busy": False}
_tailnet_lock = threading.Lock()


def _query_tailnet_host() -> Optional[str]:
    """Nome do túnel pelo ``tailscale status --json`` (Self.DNSName); sem shell, argumentos fixos."""
    try:
        import json
        import subprocess
        out = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=3)
        name = (json.loads(out.stdout).get("Self") or {}).get("DNSName", "").rstrip(".")
        if name.endswith(".ts.net") and all(c.isalnum() or c in ".-" for c in name):
            return name
    except Exception:
        pass
    return None


def _refresh_tailnet() -> None:
    host = _query_tailnet_host()
    if host != _tailnet_cache["host"]:
        logging.getLogger(__name__).info("[LIVE] Stream direto pelo túnel: %s", host or "indisponível (tailscale não respondeu)")
    with _tailnet_lock:
        _tailnet_cache.update(host=host, at=time.time(), busy=False)


def _tailnet_host() -> Optional[str]:
    """Nome do túnel em cache. Nunca bloqueia a requisição: a consulta roda numa thread
    (no início do servidor e a cada 10 min); até a primeira resposta, o stream vai pelo site."""
    with _tailnet_lock:
        ttl = 600 if _tailnet_cache["host"] else 60       # falhou: tenta de novo em 1 min
        stale = time.time() - _tailnet_cache["at"] >= ttl
        if stale and not _tailnet_cache["busy"]:
            _tailnet_cache["busy"] = True
            threading.Thread(target=_refresh_tailnet, daemon=True, name="tailnet-host").start()
        return _tailnet_cache["host"]


def direct_origin(headers: dict) -> Optional[str]:
    """Origem do túnel para o stream direto, ou None (a página já veio direto pelo túnel).

    LIVE_DIRECT_STREAM_ORIGIN: "" = automático (nome do túnel pelo ``tailscale status``),
    "off" = desligado, ou uma origem fixa (https://...). O Host que chega pela Vercel não é
    confiável para isso (medido: não é o do túnel), então o nome vem do próprio Tailscale.
    """
    cfg = (settings.LIVE_DIRECT_STREAM_ORIGIN or "").strip().rstrip("/")
    if cfg.lower() == "off":
        return None
    direct = urlsplit(cfg).netloc if cfg else _tailnet_host()
    if cfg and not direct:
        logging.getLogger(__name__).warning("LIVE_DIRECT_STREAM_ORIGIN sem esquema (use https://...): stream direto desligado")
    if not direct:
        return None
    # Quem decide é a origem da página (cabeçalho Origin, que o navegador manda no POST do ticket):
    # pela Vercel, Host/X-Forwarded-Host chegam iguais aos do acesso direto (medido em produção).
    origin = headers.get("origin", "")
    page = urlsplit(origin).netloc if origin else ""
    if page and page in (direct, headers.get("host", "")):  # página no túnel ou acesso local direto
        return None
    return cfg or f"https://{direct}"
