"""
security.py — Senhas e tokens de sessão (somente biblioteca padrão).

Senhas: scrypt (RFC 7914) com sal aleatório de 16 bytes por senha, parâmetros
gravados junto do hash para permitir endurecer no futuro sem invalidar contas:

    scrypt$<n>$<r>$<p>$<sal base64>$<hash base64>

Tokens de sessão: 32 bytes aleatórios (secrets). O banco guarda só o SHA-256 do
token; quem lê o banco não consegue reusar uma sessão.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32

PASSWORD_MIN_LEN = 8
ROLES = ("admin", "operador", "leitor")
ROLE_LABELS = {"admin": "administrador", "operador": "operador", "leitor": "leitor"}


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P,
                        dklen=SCRYPT_DKLEN)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_b64, hash_b64 = stored.split("$")
        if algo != "scrypt":
            return False
        expected = base64.b64decode(hash_b64)
        dk = hashlib.scrypt(password.encode("utf-8"), salt=base64.b64decode(salt_b64), n=int(n), r=int(r),
                            p=int(p), dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(dk, expected)


# Hash fixo para gastar o mesmo tempo quando o usuário não existe (evita descobrir
# nomes de usuário pelo tempo de resposta).
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def verify_dummy(password: str) -> None:
    verify_password(password, _DUMMY_HASH)


def password_problems(password: str, username: str = "") -> list[str]:
    """Política usual: 8+ caracteres com maiúscula, minúscula, número e símbolo."""
    problems = []
    if len(password) < PASSWORD_MIN_LEN:
        problems.append(f"use pelo menos {PASSWORD_MIN_LEN} caracteres")
    if len(password) > 128:
        problems.append("use no máximo 128 caracteres")
    if not any(c.isupper() for c in password):
        problems.append("inclua uma letra maiúscula")
    if not any(c.islower() for c in password):
        problems.append("inclua uma letra minúscula")
    if not any(c.isdigit() for c in password):
        problems.append("inclua um número")
    if not any(not c.isalnum() and not c.isspace() for c in password):
        problems.append("inclua um símbolo (ex.: ! @ # $ %)")
    if username and username.lower() in password.lower():
        problems.append("não use o nome de usuário dentro da senha")
    return problems


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("ascii", "ignore")).hexdigest()
