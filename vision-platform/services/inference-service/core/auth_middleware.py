"""
auth_middleware.py — Exige login em todo o painel e na API (middleware ASGI puro,
compatível com o SSE do Live).

Política
--------
- Públicos: /health/*, /login, /api/auth/{status,login,setup,logout}.
- Sem sessão: /api/* e /docs → 401 JSON; páginas → redirecionamento para /login.
- Senha provisória (must_change_password): só /api/auth/me, /password e /logout.
- Métodos que alteram dados (POST/PUT/PATCH/DELETE):
    * leitor → 403;
    * /api/auth/users*, /api/auth/audit, /api/auth/sessions e POST /api/reset → só admin;
    * cabeçalho Origin, se presente, precisa ser do mesmo host (defesa contra CSRF,
      junto com o cookie SameSite=Lax).
- visitante (cadastro aberto e link /demo): só o que está em VISITOR_GET/VISITOR_UNSAFE, ou
  seja, a página /teste, as câmeras públicas do Live e o teste de imagens. O resto da API
  (vídeos gravados, detecções, quadros, relatórios, mapa) → 403; o painel "/" → /teste.
- O usuário autenticado fica em request.state.user (dict com id, username, role, full_name).
"""

from __future__ import annotations

import json
import re
from typing import Optional
from urllib.parse import parse_qs, quote, urlsplit

import anyio

from core import stream_ticket
from core.settings import settings

PUBLIC_EXACT = {"/login", "/api/auth/status", "/api/auth/login", "/api/auth/setup", "/api/auth/logout",
                "/api/auth/register", "/demo", "/favicon.ico"}
PUBLIC_PREFIXES = ("/health/",)
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
ADMIN_PREFIXES = ("/api/auth/users", "/api/auth/audit", "/api/auth/sessions")
ADMIN_UNSAFE_EXACT = {"/api/reset"}
ALLOWED_WHILE_MUST_CHANGE = {"/api/auth/me", "/api/auth/password", "/api/auth/logout"}
SELF_SERVICE_UNSAFE = {"/api/auth/password", "/api/auth/logout"}
# Papel visitante: lista fechada (o que não está aqui é negado)
VISITOR_GET = {"/teste", "/api/auth/me", "/api/live/cameras", "/api/live/status", "/api/live/stream",
               "/api/demo/info", "/api/demo/animal-sim", "/api/demo/campus",
               "/api/campus/map"}       # contorno dos prédios (OpenStreetMap): dado público
# Só os arquivos de exemplo (nome exato, sem "..": o StaticFiles normaliza o caminho sozinho)
VISITOR_STATIC_RE = re.compile(r"^/static/demo/[a-z0-9-]+\.jpg$")
VISITOR_UNSAFE = {"/api/auth/password", "/api/auth/logout", "/api/live/start", "/api/live/stop",
                  "/api/live/stream-ticket", "/api/demo/detect"}


def _is_public(path: str) -> bool:
    return path in PUBLIC_EXACT or path.startswith(PUBLIC_PREFIXES)


def _cookie(headers: dict, name: str) -> Optional[str]:
    raw = headers.get("cookie", "")
    for part in raw.split(";"):
        k, _, v = part.strip().partition("=")
        if k == name:
            return v
    return None


def session_still_valid(token: Optional[str]) -> bool:
    """Para conexões longas (SSE): a sessão ainda vale? (logout, desativação, expiração)."""
    if not settings.AUTH_ENABLED:
        return True
    return bool(token) and _resolve_user(token) is not None


def _resolve_user(token: str) -> Optional[dict]:
    # Import tardio: os testes trocam SessionLocal por um banco temporário
    from infrastructure.database import database
    from infrastructure.auth_service import resolve_session
    db = database.SessionLocal()
    try:
        u = resolve_session(db, token)
        if u is None:
            return None
        return {"id": u.id, "username": u.username, "role": u.role, "full_name": u.full_name,
                "must_change_password": bool(u.must_change_password)}
    finally:
        db.close()


def _origin_allowed(origin: str, headers: dict) -> bool:
    """Mesmo host (direto ou pelo proxy) ou origem listada em AUTH_ALLOWED_ORIGINS.

    O navegador não deixa outra página forjar o cabeçalho X-Forwarded-Host numa
    requisição entre origens, então compará-lo não abre brecha de CSRF.
    """
    netloc = urlsplit(origin).netloc
    if netloc and netloc in (headers.get("host", ""), headers.get("x-forwarded-host", "")):
        return True
    allowed = {o.strip().rstrip("/") for o in settings.AUTH_ALLOWED_ORIGINS.split(",") if o.strip()}
    return origin.rstrip("/") in allowed


class AuthMiddleware:
    def __init__(self, app):
        self.app = app

    async def _send_json(self, send, status: int, payload: dict, extra_headers: Optional[list] = None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = [(b"content-type", b"application/json; charset=utf-8"),
                   (b"content-length", str(len(body)).encode())] + (extra_headers or [])
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def _redirect(self, send, location: str):
        await send({"type": "http.response.start", "status": 303,
                    "headers": [(b"location", location.encode()), (b"content-length", b"0")]})
        await send({"type": "http.response.body", "body": b""})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not settings.AUTH_ENABLED:
            return await self.app(scope, receive, send)

        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        is_api = path.startswith("/api/") or path in ("/docs", "/redoc", "/openapi.json")

        # CSRF: requisição que altera dados vinda de outra origem
        if method not in SAFE_METHODS:
            origin = headers.get("origin")
            if origin and (origin == "null" or not _origin_allowed(origin, headers)):
                return await self._send_json(send, 403, {"detail": "Origem da requisição não permitida.",
                                                         "code": "bad_origin"})

        if _is_public(path):
            return await self.app(scope, receive, send)

        token = _cookie(headers, settings.AUTH_COOKIE_NAME)
        if token is None and path == stream_ticket.STREAM_PATH and method == "GET":
            # Stream direto pelo túnel (core/stream_ticket.py): o ticket vale só para este caminho
            qs = parse_qs(scope.get("query_string", b"").decode("latin-1"))
            token = stream_ticket.redeem((qs.get("ticket") or [None])[0])
            if token:
                cookie = f"{settings.AUTH_COOKIE_NAME}={token}".encode("latin-1")
                scope = {**scope, "headers": [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"cookie"]
                         + [(b"cookie", cookie)]}
                scope.setdefault("state", {})["via_ticket"] = True
        user = await anyio.to_thread.run_sync(_resolve_user, token) if token else None
        if user is None:
            if is_api:
                return await self._send_json(send, 401, {"detail": "Faça login para continuar.",
                                                         "code": "not_authenticated"})
            qs = scope.get("query_string", b"").decode("latin-1")
            target = path + (f"?{qs}" if qs else "")
            return await self._redirect(send, "/login" + ("" if path == "/" else f"?next={quote(target)}"))

        if user["must_change_password"] and path not in ALLOWED_WHILE_MUST_CHANGE:
            if is_api:
                return await self._send_json(send, 403, {"detail": "Troque a senha provisória para continuar.",
                                                         "code": "must_change_password"})
            return await self._redirect(send, "/login?trocar=1")

        if user["role"] == "visitante":
            allowed = (path in VISITOR_UNSAFE) if method not in SAFE_METHODS else (
                path in VISITOR_GET or bool(VISITOR_STATIC_RE.match(path)))
            if not allowed:
                if method in SAFE_METHODS and not is_api and not path.startswith("/static/"):
                    return await self._redirect(send, "/teste")   # painel, /docs etc.
                return await self._send_json(send, 403, {
                    "detail": "Seu acesso é de teste: câmeras públicas e envio de imagens.", "code": "forbidden"})
        if path.startswith(ADMIN_PREFIXES) and user["role"] != "admin":
            return await self._send_json(send, 403, {"detail": "Apenas administradores.", "code": "forbidden"})
        if method not in SAFE_METHODS and path not in SELF_SERVICE_UNSAFE:
            if user["role"] == "leitor":
                return await self._send_json(send, 403, {"detail": "Seu perfil (leitor) só permite consulta.",
                                                         "code": "forbidden"})
            if path in ADMIN_UNSAFE_EXACT and user["role"] != "admin":
                return await self._send_json(send, 403, {"detail": "Apenas administradores podem apagar dados.",
                                                         "code": "forbidden"})

        scope.setdefault("state", {})["user"] = user
        return await self.app(scope, receive, send)


def current_user(request) -> Optional[dict]:
    """Usuário da requisição (None com AUTH_ENABLED=false)."""
    return getattr(request.state, "user", None)
