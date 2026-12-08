"""
auth_service.py — Regras de login, sessão e auditoria sobre o SQLite.

Funções puras de serviço (recebem a Session do SQLAlchemy); a API (api/auth.py) e o
middleware (core/auth_middleware.py) só orquestram.
"""

from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy.orm import Session

from core.security import (
    ROLES, hash_password, new_session_token, password_problems, token_hash, verify_dummy, verify_password,
)
from core.settings import settings
from infrastructure.database.models import AuditLogModel, AuthSessionModel, UserModel

logger = logging.getLogger(__name__)

USERNAME_RE = re.compile(r"^[a-z0-9._-]{3,32}$")
LAST_SEEN_RESOLUTION_S = 60      # grava last_seen_at no máximo 1x por minuto por sessão


class AuthError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def utcnow() -> datetime:
    return datetime.utcnow()


def normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def user_public(u: UserModel) -> dict:
    return {
        "id": u.id, "username": u.username, "full_name": u.full_name, "role": u.role,
        "is_active": bool(u.is_active), "must_change_password": bool(u.must_change_password),
        "created_at": u.created_at.isoformat() + "Z" if u.created_at else None,
        "last_login_at": u.last_login_at.isoformat() + "Z" if u.last_login_at else None,
        "locked_until": u.locked_until.isoformat() + "Z" if u.locked_until and u.locked_until > utcnow() else None,
    }


# ── Auditoria ────────────────────────────────────────────────────────────────

def audit(db: Session, username: Optional[str], action: str, detail: Optional[dict] = None,
          ip: Optional[str] = None, commit: bool = True) -> None:
    db.add(AuditLogModel(username=username, action=action, detail=detail or {}, ip=ip))
    if commit:
        db.commit()


# ── Usuários ─────────────────────────────────────────────────────────────────

def count_users(db: Session) -> int:
    return db.query(UserModel).count()


def count_active_admins(db: Session) -> int:
    return db.query(UserModel).filter(UserModel.role == "admin", UserModel.is_active.is_(True)).count()


def validate_new_password(password: str, username: str) -> None:
    problems = password_problems(password, username)
    if problems:
        raise AuthError("weak_password", "Senha fraca: " + "; ".join(problems) + ".")


def create_user(db: Session, username: str, password: str, role: str, full_name: Optional[str] = None,
                must_change_password: bool = False, temporary: bool = False) -> UserModel:
    """temporary=True: senha provisória gerada pelo sistema (aleatória, curta, de uso único)."""
    username = normalize_username(username)
    if not USERNAME_RE.match(username):
        raise AuthError("invalid_username",
                        "Usuário deve ter 3 a 32 caracteres: letras minúsculas, números, ponto, hífen ou sublinhado.")
    if role not in ROLES:
        raise AuthError("invalid_role", f"Papel inválido. Use um de {list(ROLES)}.")
    if db.query(UserModel).filter(UserModel.username == username).first():
        raise AuthError("username_taken", "Já existe um usuário com esse nome.", 409)
    if not temporary:
        validate_new_password(password, username)
    u = UserModel(username=username, full_name=(full_name or "").strip() or None, role=role,
                  password_hash=hash_password(password), must_change_password=must_change_password,
                  password_changed_at=utcnow())
    db.add(u)
    db.commit()
    db.refresh(u)
    return u


def set_password(db: Session, user: UserModel, new_password: str, must_change: bool = False,
                 temporary: bool = False) -> None:
    if not temporary:
        validate_new_password(new_password, user.username)
    user.password_hash = hash_password(new_password)
    user.must_change_password = must_change
    user.password_changed_at = utcnow()
    user.failed_attempts = 0
    user.locked_until = None
    db.commit()


# ── Login e sessões ──────────────────────────────────────────────────────────

# Bloqueio por (usuário, endereço): erros vindos de um endereço não trancam o dono da conta
# que entra de outro. Em memória: reiniciar o serviço também desbloqueia.
_lock_mutex = threading.Lock()
_fail_counts: dict[tuple[str, str], int] = {}
_locked: dict[tuple[str, str], datetime] = {}


def _lock_key(uname: str, ip: Optional[str]) -> tuple[str, str]:
    return (uname, ip or "?")


def unlock_user(uname: str) -> None:
    with _lock_mutex:
        for store in (_fail_counts, _locked):
            for k in [k for k in store if k[0] == uname]:
                del store[k]


def bad_credentials() -> AuthError:
    # Mesma resposta para usuário inexistente, senha errada e bloqueio: não revela quem existe.
    return AuthError("invalid_credentials", "Usuário ou senha incorretos. Após "
                     f"{settings.AUTH_MAX_FAILED} erros seguidos, aguarde {settings.AUTH_LOCK_MINUTES:g} min.", 401)


def authenticate(db: Session, username: str, password: str, ip: Optional[str] = None) -> UserModel:
    """Confere usuário e senha, com bloqueio por (usuário, endereço) após AUTH_MAX_FAILED erros.

    A resposta de erro é idêntica para usuário inexistente, senha errada e bloqueio.
    """
    uname = normalize_username(username)
    user = db.query(UserModel).filter(UserModel.username == uname).first()
    now = utcnow()
    key = _lock_key(uname, ip)
    if user is None:
        verify_dummy(password or "")
        audit(db, uname or None, "login_failed", {"motivo": "usuario_inexistente"}, ip)
        raise bad_credentials()
    with _lock_mutex:
        until = _locked.get(key)
        if until and until <= now:
            _locked.pop(key, None)
            until = None
    if until:
        verify_dummy(password or "")
        audit(db, uname, "login_blocked", {"bloqueado_ate": until.isoformat()}, ip)
        raise bad_credentials()
    if not verify_password(password or "", user.password_hash):
        with _lock_mutex:
            fails = _fail_counts.get(key, 0) + 1
            _fail_counts[key] = fails
            if fails >= settings.AUTH_MAX_FAILED:
                _locked[key] = now + timedelta(minutes=settings.AUTH_LOCK_MINUTES)
                _fail_counts.pop(key, None)
        user.failed_attempts = (user.failed_attempts or 0) + 1   # informativo (painel de usuários)
        detail = {"tentativas": fails}
        if key in _locked:
            user.locked_until = _locked[key]   # mostrado no painel; o bloqueio vale só para este endereço
            detail["bloqueado_ate"] = user.locked_until.isoformat()
        audit(db, uname, "login_failed", detail, ip, commit=False)
        db.commit()
        raise bad_credentials()
    if not user.is_active:
        audit(db, uname, "login_failed", {"motivo": "inativo"}, ip)
        raise AuthError("inactive", "Usuário desativado. Fale com um administrador.", 403)
    changed = user.password_changed_at
    if (user.must_change_password and changed is not None
            and now - changed > timedelta(hours=settings.AUTH_TEMP_PASSWORD_HOURS)):
        audit(db, uname, "login_failed", {"motivo": "senha_provisoria_vencida"}, ip)
        raise AuthError("temp_expired", "Senha provisória vencida. Peça uma nova a um administrador.", 401)
    with _lock_mutex:
        _fail_counts.pop(key, None)
    user.failed_attempts = 0
    user.locked_until = None
    user.last_login_at = now
    db.commit()
    return user


def create_session(db: Session, user: UserModel, ip: Optional[str] = None, user_agent: Optional[str] = None,
                   hours: Optional[float] = None) -> str:
    token = new_session_token()
    now = utcnow()
    db.add(AuthSessionModel(token_hash=token_hash(token), user_id=user.id, created_at=now, last_seen_at=now,
                            expires_at=now + timedelta(hours=hours or settings.AUTH_SESSION_HOURS),
                            ip=ip, user_agent=(user_agent or "")[:300]))
    # Limpeza oportunista de sessões vencidas
    db.query(AuthSessionModel).filter(AuthSessionModel.expires_at < now).delete(synchronize_session=False)
    db.commit()
    return token


def resolve_session(db: Session, token: Optional[str]) -> Optional[UserModel]:
    """Usuário da sessão, ou None se ausente, vencida, ociosa demais ou de usuário inativo."""
    if not token:
        return None
    sess = db.get(AuthSessionModel, token_hash(token))
    if sess is None:
        return None
    now = utcnow()
    idle = timedelta(minutes=settings.AUTH_IDLE_MINUTES)
    if sess.expires_at <= now or (sess.last_seen_at and now - sess.last_seen_at > idle):
        db.delete(sess)
        db.commit()
        return None
    user = db.get(UserModel, sess.user_id)
    if user is None or not user.is_active:
        db.delete(sess)
        db.commit()
        return None
    if not sess.last_seen_at or (now - sess.last_seen_at).total_seconds() >= LAST_SEEN_RESOLUTION_S:
        sess.last_seen_at = now
        db.commit()
    return user


def revoke_session(db: Session, token: Optional[str]) -> None:
    if token:
        db.query(AuthSessionModel).filter(AuthSessionModel.token_hash == token_hash(token)).delete(
            synchronize_session=False)
        db.commit()


def revoke_user_sessions(db: Session, user_id: str, keep_token: Optional[str] = None) -> int:
    q = db.query(AuthSessionModel).filter(AuthSessionModel.user_id == user_id)
    if keep_token:
        q = q.filter(AuthSessionModel.token_hash != token_hash(keep_token))
    n = q.delete(synchronize_session=False)
    db.commit()
    return n


# ── Conta de demonstração (/demo) ────────────────────────────────────────────

MAX_DEMO_SESSIONS = 300   # quem abre o link várias vezes não enche o banco de sessões


def demo_user(db: Session) -> Optional[UserModel]:
    """A conta compartilhada do link /demo (papel visitante), criada no primeiro uso.

    Senha aleatória descartada: ninguém entra nela pelo formulário de login. Devolve None
    se o administrador desativou a conta (o link para de funcionar sem mudar a configuração).
    """
    import secrets
    uname = normalize_username(settings.DEMO_USERNAME)
    u = db.query(UserModel).filter(UserModel.username == uname).first()
    if u is None:
        u = create_user(db, uname, secrets.token_urlsafe(32), "visitante", "Visitante (demonstração)",
                        temporary=True)
    if not u.is_active or u.role != "visitante":
        return None   # desativada, ou o nome foi usado por uma conta de verdade
    return u


def trim_sessions(db: Session, user_id: str, keep: int = MAX_DEMO_SESSIONS) -> None:
    old = (db.query(AuthSessionModel.token_hash).filter(AuthSessionModel.user_id == user_id)
           .order_by(AuthSessionModel.created_at.desc()).offset(keep).all())
    if old:
        db.query(AuthSessionModel).filter(AuthSessionModel.token_hash.in_([h for (h,) in old])).delete(
            synchronize_session=False)
        db.commit()
