"""Cabeçalhos de segurança em todas as respostas (pela Vercel e pelo túnel direto).

ASGI puro para não atrapalhar o stream SSE.
"""

from __future__ import annotations

from core import stream_ticket

# Só os caminhos dos tiles (não qualquer bucket S3 / serviço Esri)
_MAP_TILES = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/ "
              "https://s3.amazonaws.com/elevation-tiles-prod/")

CSP = "; ".join([
    "default-src 'self'",
    # O painel usa scripts e handlers inline (onclick); os scripts do CDN têm SRI
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net",
    # MapLibre (mapa 3D do campus) roda o processamento de tiles num worker criado de blob:
    "worker-src 'self' blob:",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdn.jsdelivr.net",
    "font-src 'self' https://fonts.gstatic.com",
    # Tiles do mapa do campus: satélite (Esri World Imagery) e relevo (AWS Terrain Tiles)
    "img-src 'self' data: blob: " + _MAP_TILES,
    "connect-src 'self' " + _MAP_TILES,
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])

_STATIC = [
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"same-origin"),
    (b"content-security-policy", CSP.encode()),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
]


class SecurityHeadersMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        headers_in = dict(scope.get("headers", []))
        https = headers_in.get(b"x-forwarded-proto", b"") == b"https" or scope.get("scheme") == "https"
        # API, painel e login nunca ficam em cache (frames têm pessoas; dados mudam a cada validação)
        no_store = path.startswith("/api/") or path in ("/", "/login", "/teste", "/demo")
        direct = stream_ticket.direct_origin({k.decode("latin-1").lower(): v.decode("latin-1")
                                              for k, v in scope.get("headers", [])})

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                names = {k.lower() for k, _ in message.get("headers", [])}
                extra = [(k, v) for k, v in _STATIC if k not in names]
                if direct:   # o stream ao vivo pode vir direto do túnel (core/stream_ticket.py)
                    extra = [(k, v.replace(b"connect-src 'self' ", b"connect-src 'self' " + direct.encode() + b" "))
                             if k == b"content-security-policy" else (k, v) for k, v in extra]
                if https:
                    extra.append((b"strict-transport-security", b"max-age=31536000"))
                hdrs = list(message.get("headers", []))
                if no_store:
                    hdrs = [(k, v) for k, v in hdrs if k.lower() not in (b"cache-control", b"etag", b"last-modified")]
                    extra.append((b"cache-control", b"no-store, private"))
                message = {**message, "headers": hdrs + extra}
            await send(message)

        return await self.app(scope, receive, send_wrapper)
