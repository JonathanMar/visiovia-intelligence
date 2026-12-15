"""
auth.py — Login, sessão, troca de senha, usuários e auditoria (/api/auth).

Ver core/auth_middleware.py para a política de acesso e docs/AUTENTICACAO.md.
"""

from __future__ import annotations

import hmac
import secrets
import threading
import time
from collections import deque
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.auth_middleware import current_user
from core.security import PASSWORD_MIN_LEN, ROLE_LABELS, ROLES
from core.settings import settings
from infrastructure import auth_service as svc
from infrastructure.database import database
from infrastructure.database.models import AuditLogModel, AuthSessionModel, UserModel

router = APIRouter(prefix="/api/auth")

# Limite por IP (além do bloqueio por conta): 20 falhas em 10 min → 429
_IP_WINDOW_S, _IP_MAX_FAILS = 600, 20
_ip_fails: dict[str, deque] = {}
_ip_lock = threading.Lock()


def get_db():
    db = database.SessionLocal()
    try:
        yield db
    finally:
        db.close()


_PROXY_HEADERS = ("x-forwarded-for", "x-forwarded-host", "forwarded", "x-real-ip",
                  "tailscale-funnel-request", "x-vercel-id", "cf-connecting-ip")


def _via_proxy(request: Request) -> bool:
    """Requisição que chegou por túnel/proxy (Tailscale Funnel, Vercel, Cloudflare...).

    O túnel entrega a conexão a partir de 127.0.0.1; sem esta checagem, qualquer pessoa
    na internet pareceria "local".
    """
    return any(h in request.headers for h in _PROXY_HEADERS)


def _ip(request: Request) -> Optional[str]:
    # O IP vindo em cabeçalho só é aceito com o segredo do proxy (PROXY_SECRET): quem chama
    # o túnel direto poderia inventar qualquer valor. Sem segredo vale o IP da conexão,
    # que o uvicorn já toma do X-Forwarded-For do túnel local.
    secret = settings.PROXY_SECRET
    if secret and hmac.compare_digest(request.headers.get("x-proxy-secret", ""), secret):
        forwarded = request.headers.get("x-vercel-forwarded-for") or request.headers.get("x-real-ip")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else None


_scrypt_slots = threading.BoundedSemaphore(4)


def _ip_blocked(ip: Optional[str]) -> bool:
    if not ip:
        return False
    with _ip_lock:
        q = _ip_fails.get(ip)
        if not q:
            return False
        while q and q[0] < time.time() - _IP_WINDOW_S:
            q.popleft()
        return len(q) >= _IP_MAX_FAILS


def _ip_fail(ip: Optional[str]) -> None:
    if ip:
        with _ip_lock:
            _ip_fails.setdefault(ip, deque()).append(time.time())


def _err(e: svc.AuthError) -> JSONResponse:
    return JSONResponse(status_code=e.status, content={"detail": e.message, "code": e.code})


def _set_cookie(resp: JSONResponse, request: Request, token: str) -> None:
    secure = settings.AUTH_COOKIE_SECURE
    if secure is None:
        secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    resp.set_cookie(settings.AUTH_COOKIE_NAME, token, httponly=True, samesite="lax", secure=secure, path="/",
                    max_age=int(settings.AUTH_SESSION_HOURS * 3600))


def _login_response(db: Session, request: Request, user: UserModel) -> JSONResponse:
    token = svc.create_session(db, user, _ip(request), request.headers.get("user-agent"))
    svc.audit(db, user.username, "login", {}, _ip(request))
    resp = JSONResponse({"status": "ok", "user": svc.user_public(user)})
    _set_cookie(resp, request, token)
    return resp


def _me(request: Request) -> dict:
    u = current_user(request)
    if u is None:   # AUTH_ENABLED=false
        return {"username": None, "role": "admin", "auth_enabled": False}
    return {**u, "auth_enabled": True}


# ── Público ──────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class SetupRequest(BaseModel):
    username: str = Field(max_length=64)
    full_name: Optional[str] = Field(default=None, max_length=120)
    password: str = Field(max_length=256)


@router.get("/status")
def auth_status(db: Session = Depends(get_db)):
    """Se o login está ativo e se falta criar o primeiro administrador."""
    return {"auth_enabled": settings.AUTH_ENABLED, "needs_setup": svc.count_users(db) == 0,
            "password_min_length": PASSWORD_MIN_LEN, "signup_enabled": settings.AUTH_SIGNUP_ENABLED,
            "demo_enabled": settings.DEMO_ENABLED}


@router.post("/setup")
def setup_first_admin(req: SetupRequest, request: Request, db: Session = Depends(get_db)):
    """Cria o primeiro administrador. Só funciona com o banco sem usuários e a partir da própria máquina."""
    if svc.count_users(db) > 0:
        return JSONResponse(status_code=409, content={"detail": "O sistema já tem usuários. Faça login.",
                                                      "code": "already_setup"})
    if _via_proxy(request) or _ip(request) not in ("127.0.0.1", "::1", "localhost", "testclient"):
        return JSONResponse(status_code=403, content={
            "detail": "O primeiro administrador só pode ser criado na própria máquina do servidor "
                      "(ou no terminal: scripts/configurar.sh primeira-vez).", "code": "setup_remote"})
    try:
        user = svc.create_user(db, req.username, req.password, "admin", req.full_name)
    except svc.AuthError as e:
        return _err(e)
    svc.audit(db, user.username, "setup_admin", {}, _ip(request))
    return _login_response(db, request, user)


class RegisterRequest(BaseModel):
    username: str = Field(max_length=64)
    full_name: Optional[str] = Field(default=None, max_length=120)
    password: str = Field(max_length=256)


# Cadastro aberto: 5 contas por endereço e 60 no total por hora (robôs não enchem o banco)
_SIGNUP_WINDOW_S, _SIGNUP_PER_IP, _SIGNUP_TOTAL = 3600, 5, 60
_signups: deque = deque()   # (instante, ip)


def _signup_allowed(ip: Optional[str]) -> bool:
    with _ip_lock:
        while _signups and _signups[0][0] < time.time() - _SIGNUP_WINDOW_S:
            _signups.popleft()
        return len(_signups) < _SIGNUP_TOTAL and sum(1 for _, i in _signups if i == ip) < _SIGNUP_PER_IP


@router.post("/register")
def register(req: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    """Conta criada pela própria pessoa: papel visitante (câmeras públicas e teste de imagens).

    Um administrador pode promover a conta depois, em Usuários.
    """
    if not settings.AUTH_SIGNUP_ENABLED:
        return JSONResponse(status_code=403, content={"detail": "O cadastro está desativado.", "code": "signup_off"})
    if svc.count_users(db) == 0:
        return JSONResponse(status_code=409, content={"detail": "Crie primeiro o administrador.",
                                                      "code": "needs_setup"})
    ip = _ip(request)
    if not _signup_allowed(ip):
        return JSONResponse(status_code=429, content={
            "detail": "Muitas contas criadas agora há pouco. Tente de novo mais tarde.", "code": "rate_limited"})
    if svc.normalize_username(req.username) == svc.normalize_username(settings.DEMO_USERNAME):
        return JSONResponse(status_code=409, content={"detail": "Já existe um usuário com esse nome.",
                                                      "code": "username_taken"})
    if not _scrypt_slots.acquire(timeout=10):
        return JSONResponse(status_code=429, content={"detail": "Servidor ocupado. Tente de novo.", "code": "busy"})
    try:
        user = svc.create_user(db, req.username, req.password, "visitante", req.full_name)
    except svc.AuthError as e:
        return _err(e)
    finally:
        _scrypt_slots.release()
    with _ip_lock:
        _signups.append((time.time(), ip))
    svc.audit(db, user.username, "user_registered", {"papel": user.role}, ip)
    return _login_response(db, request, user)


@router.post("/login")
def login(req: LoginRequest, request: Request, db: Session = Depends(get_db)):
    ip = _ip(request)
    if _ip_blocked(ip):
        return JSONResponse(status_code=429, content={
            "detail": "Muitas tentativas a partir deste endereço. Aguarde alguns minutos.", "code": "rate_limited"})
    if not _scrypt_slots.acquire(timeout=10):   # scrypt usa ~16 MB e ~50 ms: limita o paralelismo
        return JSONResponse(status_code=429, content={"detail": "Servidor ocupado. Tente de novo.",
                                                      "code": "busy"})
    try:
        user = svc.authenticate(db, req.username, req.password, ip)
    except svc.AuthError as e:
        if e.code in ("invalid_credentials", "locked"):
            _ip_fail(ip)
        return _err(e)
    finally:
        _scrypt_slots.release()
    return _login_response(db, request, user)


@router.post("/logout")
def logout(request: Request, db: Session = Depends(get_db)):
    token = request.cookies.get(settings.AUTH_COOKIE_NAME)
    if token:
        user = svc.resolve_session(db, token)
        svc.revoke_session(db, token)
        if user is not None:
            svc.audit(db, user.username, "logout", {}, _ip(request))
    resp = JSONResponse({"status": "ok"})
    resp.delete_cookie(settings.AUTH_COOKIE_NAME, path="/")
    return resp


# ── Autenticado ──────────────────────────────────────────────────────────────

class PasswordChangeRequest(BaseModel):
    current_password: str = Field(max_length=256)
    new_password: str = Field(max_length=256)


@router.get("/me")
def me(request: Request):
    return {**_me(request), "role_label": ROLE_LABELS.get(_me(request).get("role"), "")}


@router.post("/password")
def change_password(req: PasswordChangeRequest, request: Request, db: Session = Depends(get_db)):
    u = current_user(request)
    if u is None:
        return JSONResponse(status_code=400, content={"detail": "Login desativado (AUTH_ENABLED=false)."})
    if u["username"] == svc.normalize_username(settings.DEMO_USERNAME) and u["role"] == "visitante":
        return JSONResponse(status_code=403, content={"detail": "A conta de demonstração é compartilhada e não tem senha.",
                                                      "code": "forbidden"})
    user = db.get(UserModel, u["id"])
    from core.security import verify_password
    if _ip_blocked(_ip(request)):
        return JSONResponse(status_code=429, content={
            "detail": "Muitas tentativas a partir deste endereço. Aguarde alguns minutos.", "code": "rate_limited"})
    if not verify_password(req.current_password, user.password_hash):
        _ip_fail(_ip(request))   # adivinhar a senha atual com uma sessão roubada também conta
        svc.audit(db, user.username, "password_change_failed", {}, _ip(request))
        return JSONResponse(status_code=400, content={"detail": "Senha atual incorreta.", "code": "wrong_password"})
    if req.new_password == req.current_password:
        return JSONResponse(status_code=400, content={"detail": "A nova senha deve ser diferente da atual.",
                                                      "code": "same_password"})
    try:
        svc.set_password(db, user, req.new_password)
    except svc.AuthError as e:
        return _err(e)
    # Encerra as outras sessões (a atual continua)
    n = svc.revoke_user_sessions(db, user.id, keep_token=request.cookies.get(settings.AUTH_COOKIE_NAME))
    svc.audit(db, user.username, "password_changed", {"outras_sessoes_encerradas": n}, _ip(request))
    return {"status": "ok"}


# ── Administração (admin) ────────────────────────────────────────────────────

class UserCreateRequest(BaseModel):
    username: str = Field(max_length=64)
    full_name: Optional[str] = Field(default=None, max_length=120)
    role: str = "leitor"
    password: Optional[str] = Field(default=None, max_length=256)   # vazio = gera senha provisória


class UserUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, max_length=120)
    role: Optional[str] = None
    is_active: Optional[bool] = None
    reset_password: bool = False      # gera senha provisória (troca obrigatória no 1º acesso)
    unlock: bool = False


TEMP_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"   # minúsculas e dígitos sem ambiguidade (0/o, 1/l/i)


def _temp_password() -> str:
    """8 caracteres fáceis de digitar no celular (~40 bits).

    Basta porque a senha provisória serve para um único acesso: troca obrigatória,
    validade de AUTH_TEMP_PASSWORD_HOURS e bloqueio/limite de tentativas.
    """
    return "".join(secrets.choice(TEMP_ALPHABET) for _ in range(8))


@router.get("/users")
def list_users(db: Session = Depends(get_db)):
    users = db.query(UserModel).order_by(UserModel.username).all()
    return {"users": [svc.user_public(u) for u in users], "roles": {r: ROLE_LABELS[r] for r in ROLES}}


@router.post("/users")
def create_user(req: UserCreateRequest, request: Request, db: Session = Depends(get_db)):
    actor = (current_user(request) or {}).get("username")
    temp = None
    password = req.password
    if not password:
        password = temp = _temp_password()
    try:
        user = svc.create_user(db, req.username, password, req.role, req.full_name, must_change_password=True,
                               temporary=temp is not None)
    except svc.AuthError as e:
        return _err(e)
    svc.audit(db, actor, "user_created", {"usuario": user.username, "papel": user.role}, _ip(request))
    return {"status": "created", "user": svc.user_public(user), "temporary_password": temp}


@router.patch("/users/{user_id}")
def update_user(user_id: str, req: UserUpdateRequest, request: Request, db: Session = Depends(get_db)):
    actor = current_user(request) or {}
    user = db.get(UserModel, user_id)
    if user is None:
        return JSONResponse(status_code=404, content={"detail": "Usuário não encontrado."})
    changes: dict = {}
    if req.role is not None and req.role != user.role:
        if req.role not in ROLES:
            return JSONResponse(status_code=400, content={"detail": f"Papel inválido. Use um de {list(ROLES)}."})
        if user.role == "admin" and user.is_active and svc.count_active_admins(db) <= 1:
            return JSONResponse(status_code=400, content={"detail": "Não é possível rebaixar o último administrador."})
        changes["papel"] = [user.role, req.role]
        user.role = req.role
    if req.is_active is not None and req.is_active != user.is_active:
        if not req.is_active and user.role == "admin" and svc.count_active_admins(db) <= 1:
            return JSONResponse(status_code=400, content={"detail": "Não é possível desativar o último administrador."})
        if not req.is_active and user.id == actor.get("id"):
            return JSONResponse(status_code=400, content={"detail": "Você não pode desativar a própria conta."})
        changes["ativo"] = req.is_active
        user.is_active = req.is_active
    if req.full_name is not None:
        user.full_name = req.full_name.strip() or None
        changes["nome"] = user.full_name
    if req.unlock:
        svc.unlock_user(user.username)
        user.locked_until = None
        user.failed_attempts = 0
        changes["desbloqueado"] = True
    db.commit()
    temp = None
    if req.reset_password:
        temp = _temp_password()
        svc.set_password(db, user, temp, must_change=True, temporary=True)
        changes["senha_redefinida"] = True
    if "papel" in changes or changes.get("ativo") is False or req.reset_password:
        # Permissões ou credenciais mudaram: encerra as sessões do usuário
        changes["sessoes_encerradas"] = svc.revoke_user_sessions(db, user.id)
    svc.audit(db, actor.get("username"), "user_updated", {"usuario": user.username, **changes}, _ip(request))
    return {"status": "updated", "user": svc.user_public(user), "temporary_password": temp}


@router.get("/sessions")
def list_sessions(db: Session = Depends(get_db)):
    now = datetime.utcnow()
    rows = (db.query(AuthSessionModel, UserModel.username).join(UserModel, UserModel.id == AuthSessionModel.user_id)
            .filter(AuthSessionModel.expires_at > now).order_by(AuthSessionModel.last_seen_at.desc()).all())
    return {"sessions": [{"username": un, "created_at": s.created_at.isoformat() + "Z",
                          "last_seen_at": s.last_seen_at.isoformat() + "Z" if s.last_seen_at else None,
                          "ip": s.ip, "user_agent": s.user_agent} for s, un in rows]}


@router.get("/audit")
def list_audit(limit: int = Query(default=200, ge=1, le=2000), username: Optional[str] = None,
               action: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(AuditLogModel)
    if username:
        q = q.filter(AuditLogModel.username == svc.normalize_username(username))
    if action:
        q = q.filter(AuditLogModel.action == action)
    rows = q.order_by(AuditLogModel.id.desc()).limit(limit).all()
    return {"events": [{"timestamp": r.timestamp.isoformat() + "Z", "username": r.username, "action": r.action,
                        "detail": r.detail, "ip": r.ip} for r in rows]}
