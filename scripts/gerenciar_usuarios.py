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

from infrastructure.database.database import Base, SessionLocal, engine, migrate_database  # noqa: E402
from infrastructure.database.models import UserModel  # noqa: E402
from infrastructure import auth_service as svc  # noqa: E402
from api.auth import _temp_password  # noqa: E402
from core.security import ROLES  # noqa: E402
from core.settings import settings  # noqa: E402


def _user(db, username: str) -> UserModel:
    u = db.query(UserModel).filter(UserModel.username == svc.normalize_username(username)).first()
    if u is None:
        sys.exit(f"Usuário '{username}' não existe.")
    return u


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

    Base.metadata.create_all(bind=engine)
    migrate_database()
    db = SessionLocal()
    actor = f"cli:{getpass.getuser()}"
    try:
        print(f"Banco: {os.environ['SQLITE_PATH']}")
        if a.cmd == "listar":
            for u in db.query(UserModel).order_by(UserModel.username):
                flags = [] if u.is_active else ["DESATIVADO"]
                if u.must_change_password:
                    flags.append("senha provisória")
                if u.locked_until and u.locked_until > svc.utcnow():
                    flags.append(f"bloqueado até {u.locked_until:%H:%M} UTC")
                print(f"  {u.username:20s} {u.role:9s} {u.full_name or '':30s} {' · '.join(flags)}")
        elif a.cmd == "criar":
            pw = getpass.getpass("Senha: ")
            if pw != getpass.getpass("Repita a senha: "):
                sys.exit("As senhas não conferem.")
            try:
                u = svc.create_user(db, a.usuario, pw, a.papel, a.nome)
            except svc.AuthError as e:
                sys.exit(e.message)
            svc.audit(db, actor, "user_created", {"usuario": u.username, "papel": u.role, "via": "terminal"})
            print(f"Usuário '{u.username}' criado ({u.role}).")
        elif a.cmd == "redefinir-senha":
            u = _user(db, a.usuario)
            temp = _temp_password()
            svc.set_password(db, u, temp, must_change=True, temporary=True)
            svc.revoke_user_sessions(db, u.id)
            svc.audit(db, actor, "user_updated", {"usuario": u.username, "senha_redefinida": True, "via": "terminal"})
            print(f"Senha provisória de '{u.username}': {temp}\n(troca obrigatória no próximo login; vale por {settings.AUTH_TEMP_PASSWORD_HOURS} h)")
        elif a.cmd == "desbloquear":
            u = _user(db, a.usuario)
            u.locked_until, u.failed_attempts = None, 0
            db.commit()
            svc.audit(db, actor, "user_updated", {"usuario": u.username, "desbloqueado": True, "via": "terminal"})
            print(f"'{u.username}' desbloqueado.")
        elif a.cmd in ("ativar", "desativar"):
            u = _user(db, a.usuario)
            u.is_active = a.cmd == "ativar"
            db.commit()
            if not u.is_active:
                svc.revoke_user_sessions(db, u.id)
            svc.audit(db, actor, "user_updated", {"usuario": u.username, "ativo": u.is_active, "via": "terminal"})
            print(f"'{u.username}' {'ativado' if u.is_active else 'desativado'}.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
