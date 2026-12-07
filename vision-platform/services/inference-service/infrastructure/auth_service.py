"""
auth_service.py — Regras de login, sessão e auditoria sobre o SQLite.

Funções puras de serviço (recebem a Session do SQLAlchemy); a API (api/auth.py) e o
middleware (core/auth_middleware.py) só orquestram.
"""

from __future__ import annotations

import logging
import re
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
                must_change_password: bool = False) -> UserModel:
    username = normalize_username(username)
    if not USERNAME_RE.match(username):
        raise AuthError("invalid_username",
                        "Usuário deve ter 3 a 32 caracteres: letras minúsculas, números, ponto, hífen ou sublinhado.")
    if role not in ROLES:
        raise AuthError("invalid_role", f"Papel inválido. Use um de {list(ROLES)}.")
    if db.query(UserModel).filter(UserModel.username == username).first():
        raise AuthError("username_taken", "Já existe um usuário com esse nome.", 409)
    validate_new_password(password, username)
    u = UserModel(username=username, full_name=(full_name or "").strip() or None, role=role,
                  password_hash=hash_password(password), must_change_password=must_change_password,
                  password_changed_at=utcnow())
    db.add(u)
    db.commit()
    db.refresh(u)
    return u


def set_password(db: Session, user: UserModel, new_password: str, must_change: bool = False) -> None:
    validate_new_password(new_password, user.username)
    user.password_hash = hash_password(new_password)
    user.must_change_password = must_change
    user.password_changed_at = utcnow()
    user.failed_attempts = 0
    user.locked_until = None
    db.commit()


# ── Login e sessões ──────────────────────────────────────────────────────────

def authenticate(db: Session, username: str, password: str, ip: Optional[str] = None) -> UserModel:
    """Confere usuário e senha, com bloqueio após AUTH_MAX_FAILED erros seguidos.

    A mensagem de erro é a mesma para usuário inexistente e senha errada.
    """
    uname = normalize_username(username)
    user = db.query(UserModel).filter(UserModel.username == uname).first()
    now = utcnow()
    if user is None:
        verify_dummy(password or "")
        audit(db, uname or None, "login_failed", {"motivo": "usuario_inexistente"}, ip)
        raise AuthError("invalid_credentials", "Usuário ou senha incorretos.", 401)
    if user.locked_until and user.locked_until > now:
        verify_dummy(password or "")
        mins = max(1, int((user.locked_until - now).total_seconds() // 60) + 1)
        audit(db, uname, "login_blocked", {"bloqueado_ate": user.locked_until.isoformat()}, ip)
        raise AuthError("locked", f"Conta bloqueada por excesso de tentativas. Tente em {mins} min.", 423)
    if not verify_password(password or "", user.password_hash):
        user.failed_attempts = (user.failed_attempts or 0) + 1
        detail = {"tentativas": user.failed_attempts}
        if user.failed_attempts >= settings.AUTH_MAX_FAILED:
            user.locked_until = now + timedelta(minutes=settings.AUTH_LOCK_MINUTES)
            user.failed_attempts = 0
            detail["bloqueado_ate"] = user.locked_until.isoformat()
        audit(db, uname, "login_failed", detail, ip, commit=False)
        db.commit()
        raise AuthError("invalid_credentials", "Usuário ou senha incorretos.", 401)
    if not user.is_active:
        audit(db, uname, "login_failed", {"motivo": "inativo"}, ip)
        raise AuthError("inactive", "Usuário desativado. Fale com um administrador.", 403)
    user.failed_attempts = 0
    user.locked_until = None
    user.last_login_at = now
    db.commit()
    return user


def create_session(db: Session, user: UserModel, ip: Optional[str] = None, user_agent: Optional[str] = None) -> str:
    token = new_session_token()
    now = utcnow()
    db.add(AuthSessionModel(token_hash=token_hash(token), user_id=user.id, created_at=now, last_seen_at=now,
                            expires_at=now + timedelta(hours=settings.AUTH_SESSION_HOURS),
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
