"""Limite de tamanho do corpo nas rotas abertas a visitantes (ASGI puro).

Sem isto o Starlette recebe e grava em disco o multipart inteiro antes de o endpoint
conferir o tamanho: uploads de vários GB encheriam o disco (banco e vídeos incluídos).
Os uploads de vídeo da equipe (/api/upload/*) não passam por aqui.
"""

from __future__ import annotations

import json

LIMITS = (                       # (prefixo, bytes)
    ("/api/demo/", 11 * 1024 * 1024),
    ("/api/auth/", 64 * 1024),
)


def _limit(path: str):
    for prefix, n in LIMITS:
        if path.startswith(prefix):
            return n
    return None


class BodyLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def _too_large(self, send):
        body = json.dumps({"detail": "Arquivo muito grande (máximo de 10 MB)."}, ensure_ascii=False).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json; charset=utf-8"),
                                (b"content-length", str(len(body)).encode()), (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        limit = _limit(scope.get("path", "")) if scope["type"] == "http" else None
        if limit is None:
            return await self.app(scope, receive, send)
        for k, v in scope.get("headers", []):
            if k == b"content-length":
                try:
                    if int(v) > limit:
                        return await self._too_large(send)
                except ValueError:
                    return await self._too_large(send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:          # corpo sem Content-Length (chunked): corta a leitura
                    return {"type": "http.disconnect"}
            return msg

        return await self.app(scope, limited_receive, send)
