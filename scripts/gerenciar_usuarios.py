#!/usr/bin/env python3
"""Gerencia usuários do VisioVia pelo terminal (recuperação de acesso e primeiro administrador).

Uso (mesmo banco do ./start.sh; sobrescreva com SQLITE_PATH=...):
    .venv/bin/python scripts/gerenciar_usuarios.py listar
    .venv/bin/python scripts/gerenciar_usuarios.py criar <usuario> --papel admin [--nome "Nome Completo"]
    .venv/bin/python scripts/gerenciar_usuarios.py redefinir-senha <usuario>      # gera senha provisória
    .venv/bin/python scripts/gerenciar_usuarios.py desbloquear <usuario>
    .venv/bin/python scripts/gerenciar_usuarios.py ativar <usuario> | desativar <usuario>

A senha é pedida no terminal (sem eco) em "criar"; "redefinir-senha" gera uma
provisória e obriga a troca no próximo login. Todas as ações vão para a auditoria.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SERVICE = REPO / "vision-platform" / "services" / "inference-service"
sys.path.insert(0, str(SERVICE))
os.environ.setdefault("RTSP_URL", "disabled://cli")
# Mesma pasta padrão do start.sh (Linux/macOS) e do start.ps1 (Windows)
_DEFAULT_DATA = (Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VisioVia" if os.name == "nt"
                 else Path.home() / ".local/share/visiovia-dev")
os.environ.setdefault("SQLITE_PATH", str(Path(os.environ.get("VISIOVIA_DATA_DIR", _DEFAULT_DATA)) / "visiovia.db"))
_DATA = Path(os.environ["SQLITE_PATH"]).expanduser().parent
if not _DATA.exists():                    # máquina nova (antes do 1º start): só o próprio usuário lê o banco
    _DATA.mkdir(parents=True, mode=0o700)

from infrastructure.database.database import Base, SessionLocal, engine, migrate_database  # noqa: E402
from infrastructure.database.models import UserModel  # noqa: E402
from infrastructure import auth_service as svc  # noqa: E402
from api.auth import _temp_password  # noqa: E402
from core.security import ROLES  # noqa: E402
from core.settings import settings  # noqa: E402


class Erro(Exception):
    """Falha que vira mensagem para quem está no terminal."""


def _user(db, username: str) -> UserModel:
    u = db.query(UserModel).filter(UserModel.username == svc.normalize_username(username)).first()
    if u is None:
        raise Erro(f"Usuário '{username}' não existe.")
    return u


def preparar_banco() -> None:
    Base.metadata.create_all(bind=engine)
    migrate_database()


def ator() -> str:
    """Quem fez a ação (auditoria). No Linux/macOS vem do uid, não da variável USER (que qualquer um troca)."""
    try:
        import pwd
        return f"cli:{pwd.getpwuid(os.getuid()).pw_name}"
    except Exception:   # Windows ou uid sem nome (contêiner)
        try:
            return f"cli:{getpass.getuser()}"
        except Exception:
            return "cli"


def listar(db) -> list[str]:
    linhas = []
    for u in db.query(UserModel).order_by(UserModel.username):
        flags = [] if u.is_active else ["DESATIVADO"]
        if u.must_change_password:
            flags.append("senha provisória")
        if u.locked_until and u.locked_until > svc.utcnow():
            flags.append(f"bloqueado até {u.locked_until:%H:%M} UTC")
        linhas.append(f"  {u.username:20s} {u.role:9s} {u.full_name or '':30s} {' · '.join(flags)}".rstrip())
    return linhas


def criar(db, usuario: str, senha: str, papel: str = "operador", nome: str | None = None) -> UserModel:
    try:
        u = svc.create_user(db, usuario, senha, papel, nome)
    except svc.AuthError as e:
        raise Erro(e.message) from None
    svc.audit(db, ator(), "user_created", {"usuario": u.username, "papel": u.role, "via": "terminal"})
    return u


def redefinir_senha(db, usuario: str) -> str:
    u = _user(db, usuario)
    temp = _temp_password()
    svc.set_password(db, u, temp, must_change=True, temporary=True)
    svc.revoke_user_sessions(db, u.id)
    svc.audit(db, ator(), "user_updated", {"usuario": u.username, "senha_redefinida": True, "via": "terminal"})
    return temp


def desbloquear(db, usuario: str) -> None:
    u = _user(db, usuario)
    u.locked_until, u.failed_attempts = None, 0
    db.commit()
    svc.audit(db, ator(), "user_updated", {"usuario": u.username, "desbloqueado": True, "via": "terminal"})


def ativar(db, usuario: str, ativo: bool) -> None:
    u = _user(db, usuario)
    u.is_active = ativo
    db.commit()
    if not ativo:
        svc.revoke_user_sessions(db, u.id)
    svc.audit(db, ator(), "user_updated", {"usuario": u.username, "ativo": ativo, "via": "terminal"})


def pedir_senha() -> str:
    pw = getpass.getpass("Senha: ")
    if pw != getpass.getpass("Repita a senha: "):
        raise Erro("As senhas não conferem.")
    return pw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("listar")
    c = sub.add_parser("criar")
    c.add_argument("usuario")
    c.add_argument("--papel", choices=ROLES, default="operador")
    c.add_argument("--nome", default=None)
    for name in ("redefinir-senha", "desbloquear", "ativar", "desativar"):
        sub.add_parser(name).add_argument("usuario")
    a = ap.parse_args()

    preparar_banco()
    db = SessionLocal()
    try:
        print(f"Banco: {os.environ['SQLITE_PATH']}")
        if a.cmd == "listar":
            print("\n".join(listar(db)) or "  (nenhum usuário)")
        elif a.cmd == "criar":
            u = criar(db, a.usuario, pedir_senha(), a.papel, a.nome)
            print(f"Usuário '{u.username}' criado ({u.role}).")
        elif a.cmd == "redefinir-senha":
            temp = redefinir_senha(db, a.usuario)
            print(f"Senha provisória de '{svc.normalize_username(a.usuario)}': {temp}\n"
                  f"(troca obrigatória no próximo login; vale por {settings.AUTH_TEMP_PASSWORD_HOURS} h)")
        elif a.cmd == "desbloquear":
            desbloquear(db, a.usuario)
            print(f"'{svc.normalize_username(a.usuario)}' desbloqueado.")
        elif a.cmd in ("ativar", "desativar"):
            ativar(db, a.usuario, a.cmd == "ativar")
            print(f"'{svc.normalize_username(a.usuario)}' {'ativado' if a.cmd == 'ativar' else 'desativado'}.")
    except Erro as e:
        sys.exit(str(e))
    finally:
        db.close()


if __name__ == "__main__":
    main()
