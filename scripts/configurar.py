#!/usr/bin/env python3
"""
Assistente de configuração do VisioVia pelo terminal (Linux, macOS, Windows e Docker).

    ./scripts/configurar.sh                 # menu (Windows: .\\scripts\\configurar.ps1)
    ./scripts/configurar.sh status          # situação da instalação
    ./scripts/configurar.sh primeira-vez    # administrador + opções principais (o setup chama no fim)
    ./scripts/configurar.sh usuarios        # criar, listar, redefinir senha, desbloquear, (des)ativar
    ./scripts/configurar.sh opcoes          # perguntas sobre as opções principais do .env
    ./scripts/configurar.sh set CHAVE=valor [CHAVE=valor ...]   # altera o .env sem perguntas
    ./scripts/configurar.sh modelos         # confere (e baixa) os modelos

Os wrappers usam o Python do .venv; direto: .venv/bin/python scripts/configurar.py ...
No Docker: docker compose exec visiovia python /opt/visiovia/scripts/configurar.py usuarios

O banco é o mesmo do ./start.sh e do .\\start.ps1 (sobrescreva com SQLITE_PATH=...). As opções valem
no próximo início do serviço.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import gerenciar_usuarios as gu   # mesma pasta; define SQLITE_PATH e importa o serviço

REPO = gu.REPO
ENV_FILE = gu.SERVICE / ".env"
ENV_EXAMPLE = gu.SERVICE / ".env.example"
NO_DOCKER = os.environ.get("VISIOVIA_DOCKER") == "1"
CMD = ("docker compose exec visiovia python /opt/visiovia/scripts/configurar.py" if NO_DOCKER
       else ".\\scripts\\configurar.ps1" if os.name == "nt" else "./scripts/configurar.sh")
KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
ROLES = [r for r in gu.ROLES if r != "visitante"]   # visitante nasce do cadastro aberto / demo

# (chave, pergunta, tipo, ajuda)
OPCOES = [
    ("AUTH_SIGNUP_ENABLED", "Permitir que qualquer pessoa crie uma conta de visitante (cadastro aberto)?", "bool",
     "Visitantes só testam imagens e veem o mapa; nunca veem vídeos gravados nem a fila de validação."),
    ("DEMO_ENABLED", "Ativar o link de demonstração /demo (entra como visitante sem cadastro)?", "bool", ""),
    ("VIDEOS_DIR", "Pasta com vídeos gravados para o modo ao vivo (vazio = nenhuma)", "dir",
     "Cada vídeo da pasta vira uma câmera 'video:<arquivo>' no painel."),
    ("INFERENCE_DEVICE", "Onde rodar os modelos", "choice:auto,cpu,cuda",
     "auto usa a placa de vídeo NVIDIA se o onnxruntime-gpu estiver instalado (docs/INSTALACAO.md)."),
    ("LIVE_PHONE", "Detectar celular ao volante nas câmeras ao vivo (experimental, pesado)?", "bool", ""),
    ("AUTH_ALLOWED_ORIGINS", "Endereço público do painel, se houver (ex.: https://painel.exemplo.br; vazio = só local)",
     "str", "Necessário quando o painel fica atrás de um domínio/proxy HTTPS."),
    ("SURVEY_URL", "Link de um questionário para mostrar na página /teste (vazio = nenhum)", "str", ""),
]
TRUE = {"s", "sim", "y", "yes", "true", "1"}
FALSE = {"n", "nao", "não", "no", "false", "0"}


class Sair(Exception):
    pass


# ── .env ──────────────────────────────────────────────────────────────────────

def ler_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Valores ativos (linhas não comentadas) do .env."""
    out: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*([A-Z][A-Z0-9_]*)\s*=(.*)$", line)
            if m:
                out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def _formatar(valor: str) -> str:
    if any(c in valor for c in "\r\n\0"):
        raise ValueError("o valor não pode ter quebra de linha")
    return f'"{valor}"' if (" " in valor or "#" in valor) and '"' not in valor else valor


def gravar_env(alteracoes: dict[str, str], path: Path = ENV_FILE, exemplo: Path = ENV_EXAMPLE) -> None:
    """Altera chaves no .env mantendo comentários e ordem; descomenta a linha de exemplo se existir."""
    for k in alteracoes:
        if not KEY_RE.match(k):
            raise ValueError(f"chave inválida: {k!r}")
    if not path.exists():
        path.write_text(exemplo.read_text(encoding="utf-8") if exemplo.exists() else "", encoding="utf-8")
        if os.name != "nt":
            path.chmod(0o600)
    linhas = path.read_text(encoding="utf-8").splitlines()
    pendentes = dict(alteracoes)
    for padrao in (r"^\s*{k}\s*=", r"^\s*#\s*{k}\s*="):          # primeiro a linha ativa, depois a comentada
        for i, line in enumerate(linhas):
            for k in list(pendentes):
                if re.match(padrao.format(k=re.escape(k)), line):
                    linhas[i] = f"{k}={_formatar(pendentes.pop(k))}"
    for k, v in pendentes.items():
        linhas.append(f"{k}={_formatar(v)}")
    path.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def chaves_conhecidas() -> set[str]:
    return set(gu.settings.__class__.model_fields)


# ── entrada no terminal ──────────────────────────────────────────────────────

def perguntar(texto: str, padrao: str = "") -> str:
    try:
        r = input(f"{texto}{f' [{padrao}]' if padrao else ''}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise Sair() from None
    return r or padrao


def sim_nao(texto: str, padrao: bool) -> bool:
    while True:
        r = perguntar(f"{texto} (s/n)", "s" if padrao else "n").lower()
        if r in TRUE:
            return True
        if r in FALSE:
            return False
        print("  Responda s ou n.")


def _bool_env(v: str | None, padrao: bool) -> bool:
    return padrao if v is None or v == "" else v.lower() in TRUE


# ── ações ────────────────────────────────────────────────────────────────────

def _db():
    gu.preparar_banco()
    return gu.SessionLocal()


def contar_admins(db) -> int:
    return db.query(gu.UserModel).filter(gu.UserModel.role == "admin", gu.UserModel.is_active.is_(True)).count()


def status() -> int:
    sys.path.insert(0, str(REPO / "scripts"))
    import download_models as dm
    import json
    print("== Situação da instalação ==")
    print(f"Python:        {sys.version.split()[0]} ({sys.executable})")
    if NO_DOCKER:
        print("Configuração:  variáveis do contêiner (edite o .env no computador e rode: docker compose up -d)")
    else:
        print(f"Configuração:  {ENV_FILE} {'(ok)' if ENV_FILE.exists() else '(ainda não existe: rode o setup ou opcoes)'}")
    falta = []
    manifest = json.loads(dm.MANIFEST.read_text(encoding="utf-8"))
    for e in manifest["models"]:
        ok = dm.is_ok(dm.MODELS_DIR / e["file"], e)
        if not ok and e["required"]:
            falta.append(e["file"])
        print(f"  modelo {e['file']:28s} {'ok' if ok else 'FALTA' if e['required'] else 'falta (opcional)'}")
    db = _db()
    try:
        n = db.query(gu.UserModel).count()
        adm = contar_admins(db)
    finally:
        db.close()
    print(f"Banco:         {os.environ['SQLITE_PATH']} ({n} usuário(s), {adm} administrador(es) ativo(s))")
    env = ler_env() if not NO_DOCKER else dict(os.environ)
    print(f"Cadastro aberto: {'sim' if _bool_env(env.get('AUTH_SIGNUP_ENABLED'), True) else 'não'} · "
          f"/demo: {'sim' if _bool_env(env.get('DEMO_ENABLED'), True) else 'não'}")
    pend = []
    if falta:
        pend.append("baixar os modelos: " + ("python3 scripts/download_models.py (no computador)" if NO_DOCKER else f"{CMD} modelos"))
    if not adm:
        pend.append(f"criar o administrador: {CMD} primeira-vez")
    print("\nTudo pronto." if not pend else "\nFalta:\n  - " + "\n  - ".join(pend))
    return 0 if not pend else 1


def criar_usuario_interativo(papel_padrao: str = "operador", usuario_padrao: str = "") -> None:
    usuario = perguntar("Nome de usuário (letras, números, . _ -)", usuario_padrao)
    if not usuario:
        print("  Cancelado.")
        return
    papel = perguntar(f"Papel ({' / '.join(ROLES)})", papel_padrao).lower()
    if papel not in ROLES:
        print(f"  Papel inválido: {papel}")
        return
    nome = perguntar("Nome completo (opcional)") or None
    print("  A senha precisa de 8+ caracteres com maiúscula, minúscula, número e símbolo (ex.: ! @ #).\n"
          "  Ela não aparece enquanto você digita.")
    for _ in range(3):
        db = _db()
        try:
            u = gu.criar(db, usuario, gu.pedir_senha(), papel, nome)
            print(f"  Usuário '{u.username}' criado ({u.role}).")
            return
        except gu.Erro as e:
            print(f"  {e}")
            if "já existe" in str(e).lower():
                return
        except (EOFError, KeyboardInterrupt):
            raise Sair() from None
        finally:
            db.close()
    print("  Não foi criado. Tente de novo pelo menu de usuários.")


def menu_usuarios() -> None:
    acoes = {
        "1": "Listar usuários", "2": "Criar usuário", "3": "Redefinir senha (gera senha provisória)",
        "4": "Desbloquear", "5": "Desativar", "6": "Reativar", "0": "Voltar",
    }
    while True:
        print("\n== Usuários ==")
        for k, v in acoes.items():
            print(f"  {k}) {v}")
        op = perguntar("Escolha", "0")
        if op == "0":
            return
        if op == "2":
            criar_usuario_interativo()
            continue
        db = _db()
        try:
            if op == "1":
                print("\n".join(gu.listar(db)) or "  (nenhum usuário)")
            elif op in ("3", "4", "5", "6"):
                u = perguntar("Usuário")
                if not u:
                    continue
                if op == "3":
                    temp = gu.redefinir_senha(db, u)
                    print(f"  Senha provisória: {temp}\n  (troca obrigatória no próximo login; vale por "
                          f"{gu.settings.AUTH_TEMP_PASSWORD_HOURS} h)")
                elif op == "4":
                    gu.desbloquear(db, u)
                    print("  Desbloqueado.")
                elif op == "5":
                    if not sim_nao(f"Desativar '{u}' e encerrar as sessões dele?", False):
                        continue
                    gu.ativar(db, u, False)
                    print("  Desativado.")
                else:
                    gu.ativar(db, u, True)
                    print("  Reativado.")
            else:
                print("  Opção inválida.")
        except gu.Erro as e:
            print(f"  {e}")
        finally:
            db.close()


def opcoes_interativo() -> None:
    if NO_DOCKER:
        print("No Docker, as opções ficam no .env do computador (vision-platform/services/inference-service/.env),\n"
              "que o docker compose lê. Depois de editar: docker compose up -d")
        return
    atual = ler_env()
    novas: dict[str, str] = {}
    print("\n== Opções principais (Enter mantém o valor entre colchetes) ==")
    for chave, pergunta, tipo, ajuda in OPCOES:
        if ajuda:
            print(f"  {ajuda}")
        valor = atual.get(chave, "")
        efetivo = valor                       # o que vale hoje (o padrão do serviço se a chave não está no .env)
        if tipo == "bool":
            padrao = _bool_env(valor, chave not in ("LIVE_PHONE",))
            efetivo = "true" if padrao else "false"
            novo = "true" if sim_nao(pergunta, padrao) else "false"
        elif tipo.startswith("choice:"):
            escolhas = tipo.split(":", 1)[1].split(",")
            efetivo = valor or escolhas[0]
            novo = ""
            while novo not in escolhas:
                novo = perguntar(f"{pergunta} ({'/'.join(escolhas)})", valor or escolhas[0]).lower()
        elif tipo == "dir":
            novo = perguntar(pergunta, valor)
            if novo and not Path(novo).expanduser().is_dir():
                print(f"  Aviso: a pasta {novo} não existe (ainda).")
            novo = str(Path(novo).expanduser()) if novo else ""
        else:
            novo = perguntar(pergunta, valor)
        if novo != efetivo:
            novas[chave] = novo
    if not novas:
        print("Nada mudou.")
        return
    gravar_env(novas)
    print(f"Gravado em {ENV_FILE}: " + ", ".join(novas) + ". Vale no próximo início do serviço.")


def set_cli(pares: list[str]) -> int:
    if NO_DOCKER:
        print("No Docker, edite o .env do computador e rode: docker compose up -d", file=sys.stderr)
        return 2
    conhecidas = chaves_conhecidas()
    alter: dict[str, str] = {}
    for p in pares:
        if "=" not in p:
            print(f"Use CHAVE=valor (recebido: {p!r})", file=sys.stderr)
            return 2
        k, v = p.split("=", 1)
        k = k.strip().upper()
        if not KEY_RE.match(k):
            print(f"Chave inválida: {k!r}", file=sys.stderr)
            return 2
        if k not in conhecidas:
            print(f"Aviso: {k} não é uma opção conhecida do serviço (core/settings.py); gravando mesmo assim.")
        alter[k] = v
    try:
        gravar_env(alter)
    except ValueError as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 2
    print(f"Gravado em {ENV_FILE}: {', '.join(alter)}. Vale no próximo início do serviço.")
    return 0


def modelos() -> int:
    import download_models as dm
    return dm.main([])


def primeira_vez() -> int:
    print("== Configuração inicial do VisioVia ==")
    db = _db()
    try:
        tem_admin = contar_admins(db) > 0
    finally:
        db.close()
    if tem_admin:
        print("Já existe um administrador.")
    else:
        print("Vamos criar o administrador (quem gerencia usuários e configura o painel).")
        criar_usuario_interativo("admin", "admin")
    if not NO_DOCKER and sim_nao("Quer revisar as opções principais agora (cadastro aberto, /demo, vídeos...)?", False):
        opcoes_interativo()
    print(f"\nPara mudar depois: {CMD}")
    return 0


def menu() -> int:
    itens = {"1": ("Situação da instalação", status), "2": ("Usuários", menu_usuarios),
             "3": ("Opções principais (.env)", opcoes_interativo), "4": ("Conferir e baixar modelos", modelos),
             "0": ("Sair", None)}
    while True:
        print("\n== VisioVia: configuração ==")
        for k, (v, _) in itens.items():
            print(f"  {k}) {v}")
        op = perguntar("Escolha", "0")
        if op == "0":
            return 0
        if op in itens:
            print()
            itens[op][1]()
        else:
            print("  Opção inválida.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", nargs="?", default="menu",
                    choices=["menu", "status", "primeira-vez", "usuarios", "opcoes", "set", "modelos"])
    ap.add_argument("pares", nargs="*", help="CHAVE=valor (só com 'set')")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        if a.comando == "set":
            return set_cli(a.pares)
        if a.comando == "status":
            return status()
        if a.comando == "modelos":
            return modelos()
        if a.comando == "primeira-vez":
            return primeira_vez()
        if a.comando == "usuarios":
            menu_usuarios()
            return 0
        if a.comando == "opcoes":
            opcoes_interativo()
            return 0
        return menu()
    except Sair:
        print("Saindo.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
