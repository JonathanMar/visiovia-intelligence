#!/usr/bin/env python3
"""
Assistente de configuração do VisioVia pelo terminal (Linux, macOS, Windows e Docker).

    ./scripts/configurar.sh                 # menu (Windows: .\\scripts\\configurar.ps1)
    ./scripts/configurar.sh status          # situação da instalação
    ./scripts/configurar.sh primeira-vez    # administrador + opções principais (o setup chama no fim)
    ./scripts/configurar.sh usuarios        # criar, listar, redefinir senha, desbloquear, (des)ativar
    ./scripts/configurar.sh opcoes          # perguntas sobre as opções principais do .env
    ./scripts/configurar.sh set CHAVE=valor [CHAVE=valor ...]   # altera o .env sem perguntas
    ./scripts/configurar.sh set PROXY_SECRET                    # sem "=": o valor é pedido sem aparecer
    ./scripts/configurar.sh set AUTH_COOKIE_SECURE=-            # "-" volta a opção para o padrão
    ./scripts/configurar.sh modelos         # confere (e baixa) os modelos

Os wrappers usam o Python do .venv; direto: .venv/bin/python scripts/configurar.py ...
No Docker: docker compose exec visiovia python /opt/visiovia/scripts/configurar.py usuarios

O banco é o mesmo do ./start.sh e do .\\start.ps1 (sobrescreva com SQLITE_PATH=...). As opções do .env
valem no próximo início do serviço.
"""

from __future__ import annotations

import argparse
import getpass
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import gerenciar_usuarios as gu   # mesma pasta; define SQLITE_PATH e importa o serviço

REPO = gu.REPO
ENV_FILE = gu.SERVICE / ".env"
ENV_EXAMPLE = gu.SERVICE / ".env.example"
EM_DOCKER = os.environ.get("VISIOVIA_DOCKER") == "1"
CMD = ("docker compose exec visiovia python /opt/visiovia/scripts/configurar.py" if EM_DOCKER
       else ".\\scripts\\configurar.ps1" if os.name == "nt" else "./scripts/configurar.sh")
REINICIAR = ("Para valer agora, reinicie o serviço: Ctrl+C e " +
             (".\\start.ps1." if os.name == "nt" else "./start.sh."))
KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
SENSIVEL_RE = re.compile(r"SECRET|TOKEN|PASSWORD|SENHA|KEY$")
# start.sh/start.ps1 definem estas variáveis no ambiente quando elas não existem, e o ambiente vence o .env
DEFINIDAS_PELO_START = {"SQLITE_PATH", "FRAMES_DIR", "RTSP_URL", "SAVE_FRAMES", "ENABLE_BACKGROUND_PIPELINE",
                        "ALLOW_SYNTHETIC_DEMO", "CAMERA_ID", "LOG_LEVEL"}
ROLES = [r for r in gu.ROLES if r != "visitante"]   # visitante nasce do cadastro aberto / demo
APAGAR = "-"

# (chave, pergunta, tipo, ajuda)
OPCOES = [
    ("AUTH_SIGNUP_ENABLED", "Permitir que qualquer pessoa crie uma conta de visitante (cadastro aberto)?", "bool",
     "Visitantes só testam imagens e veem o mapa; nunca veem vídeos gravados nem a fila de validação."),
    ("DEMO_ENABLED", "Ativar o link de demonstração /demo (entra como visitante sem cadastro)?", "bool", ""),
    ("VIDEOS_DIR", "Pasta com vídeos gravados para o modo ao vivo ('-' volta para videos_local/ do projeto)", "dir",
     "Cada vídeo da pasta vira uma câmera 'video:<arquivo>' no painel."),
    ("INFERENCE_DEVICE", "Onde rodar os modelos", "choice:auto,cpu,cuda",
     "auto usa a placa de vídeo NVIDIA se o onnxruntime-gpu estiver instalado (docs/INSTALACAO.md)."),
    ("LIVE_PHONE", "Detectar celular ao volante nas câmeras ao vivo (experimental, pesado)?", "bool", ""),
    ("AUTH_ALLOWED_ORIGINS", "Endereço público do painel, se houver (ex.: https://painel.exemplo.br; '-' = nenhum)",
     "origem", "Necessário quando o painel fica atrás de um domínio/proxy HTTPS. Só o endereço, sem caminho."),
    ("SURVEY_URL", "Link de um questionário para mostrar na página /teste ('-' = nenhum)", "url", ""),
]
TRUE = {"s", "sim", "y", "yes", "true", "1", "on", "t"}
FALSE = {"n", "nao", "não", "no", "false", "0", "off", "f"}


class Sair(Exception):
    pass


# ── .env ──────────────────────────────────────────────────────────────────────

def ler_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Valores do .env exatamente como o serviço lê (python-dotenv, o mesmo do pydantic-settings)."""
    from dotenv import dotenv_values
    if not path.is_file():
        return {}
    return {k.upper(): (v or "") for k, v in dotenv_values(path).items()}


def _formatar(valor: str) -> str:
    """Valor no formato do python-dotenv: sem aspas se for simples; senão entre aspas simples, sem expansões."""
    if any(c in valor for c in "\r\n\0"):
        raise ValueError("o valor não pode ter quebra de linha")
    if "${" in valor:      # o python-dotenv (leitor do serviço) troca ${VAR} pelo valor da variável
        raise ValueError("o valor não pode conter ${...}")
    if re.fullmatch(r"[A-Za-z0-9_./:@,+=%-]*", valor):
        return valor
    return "'" + valor.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _linha_da_chave(k: str) -> re.Pattern:
    return re.compile(rf"^\s*(?:export\s+)?{re.escape(k)}\s*=", re.IGNORECASE)


def _restringir_no_windows(path: Path) -> None:
    if os.name == "nt":
        try:
            subprocess.run(["icacls", str(path), "/inheritance:r", "/grant:r", f"{os.environ.get('USERNAME', '')}:(R,W)"],
                           check=False, capture_output=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            pass


def gravar_env(alteracoes: dict[str, str | None], path: Path = ENV_FILE, exemplo: Path = ENV_EXAMPLE) -> None:
    """Altera chaves no .env mantendo comentários e ordem.

    Troca todas as linhas ativas da chave (o dotenv usa a última); se não houver, descomenta a do exemplo ou
    acrescenta no fim. Valor None comenta a chave (volta ao padrão do serviço). Gravação atômica, permissão 600.
    """
    for k in alteracoes:
        if not KEY_RE.match(k):
            raise ValueError(f"chave inválida: {k!r}")
    novo_arquivo = not path.exists()
    texto = path.read_text(encoding="utf-8") if not novo_arquivo else (
        exemplo.read_text(encoding="utf-8") if exemplo.exists() else "")
    linhas = texto.splitlines()
    for k, v in alteracoes.items():
        ativa = _linha_da_chave(k)
        comentada = re.compile(rf"^\s*#\s*{re.escape(k)}\s*=")
        idx = [i for i, ln in enumerate(linhas) if ativa.match(ln)]
        if v is None:
            for i in idx:
                linhas[i] = "# " + linhas[i].lstrip()
            continue
        nova = f"{k}={_formatar(v)}"
        if idx:
            for i in idx:
                linhas[i] = nova
        else:
            com = [i for i, ln in enumerate(linhas) if comentada.match(ln)]
            if com:
                linhas[com[0]] = nova
            else:
                linhas.append(nova)
    modo = 0o600 if novo_arquivo else (path.stat().st_mode & 0o777)
    fd, tmp = tempfile.mkstemp(prefix=".env.", dir=path.parent)
    try:
        os.chmod(tmp, modo) if os.name != "nt" else None
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(linhas) + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    _restringir_no_windows(path)          # os.replace troca o arquivo: a ACL restrita vale de novo


def campos() -> dict:
    return gu.settings.__class__.model_fields


def validar(k: str, v: str) -> str:
    """Normaliza e valida um valor contra o tipo da opção no serviço (evita um .env que impede o início)."""
    import json
    import typing
    from pydantic import TypeAdapter, ValidationError
    tipo = campos()[k].annotation
    args = [a for a in typing.get_args(tipo) if a is not type(None)]
    if tipo is bool or args == [bool]:
        lv = v.strip().lower()
        if lv in TRUE:
            return "true"
        if lv in FALSE:
            return "false"
        raise ValueError(f"{k} aceita sim/não (true/false), não {v!r}")
    origem = typing.get_origin(args[0] if len(args) == 1 else tipo)
    try:
        if origem in (list, tuple, set, dict):       # o pydantic-settings lê esses tipos do .env como JSON
            TypeAdapter(tipo).validate_python(json.loads(v))
        else:
            TypeAdapter(tipo).validate_python(v)
    except (ValidationError, ValueError):
        raise ValueError(f"valor inválido para {k}: {v!r}") from None
    return v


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
    return padrao if v is None or v == "" else v.strip().lower() in TRUE


# ── ações ────────────────────────────────────────────────────────────────────

def _db():
    gu.preparar_banco()
    return gu.SessionLocal()


def contar_admins(db) -> int:
    return db.query(gu.UserModel).filter(gu.UserModel.role == "admin", gu.UserModel.is_active.is_(True)).count()


def status() -> int:
    import json
    import download_models as dm
    print("== Situação da instalação ==")
    print(f"Python:        {sys.version.split()[0]} ({sys.executable})")
    if EM_DOCKER:
        print("Configuração:  variáveis do contêiner (edite o .env no computador e rode: docker compose up -d)")
    else:
        print(f"Configuração:  {ENV_FILE} {'(ok)' if ENV_FILE.exists() else '(ainda não existe: rode o setup ou opcoes)'}")
    falta = []
    manifest = json.loads(dm.MANIFEST.read_text(encoding="utf-8"))
    print("Modelos:")
    for e in manifest["models"]:
        ok = dm.is_ok(dm.MODELS_DIR / e["file"], e)
        if not ok and e["required"]:
            falta.append(e["file"])
        print(f"  {e['file']:30s} {'ok' if ok else 'FALTA' if e['required'] else 'falta (opcional)'}")
    db = _db()
    try:
        n = db.query(gu.UserModel).count()
        adm = contar_admins(db)
    finally:
        db.close()
    print(f"Banco:         {os.environ['SQLITE_PATH']} ({n} usuário(s), {adm} administrador(es) ativo(s))")
    env = dict(os.environ) if EM_DOCKER else ler_env()
    print(f"Cadastro aberto: {'sim' if _bool_env(env.get('AUTH_SIGNUP_ENABLED'), True) else 'não'} · "
          f"/demo: {'sim' if _bool_env(env.get('DEMO_ENABLED'), True) else 'não'}")
    pend = []
    if falta:
        pend.append("baixar os modelos: " + ("python3 scripts/download_models.py (no computador)" if EM_DOCKER
                                             else f"{CMD} modelos"))
    if not adm:
        pend.append(f"criar o administrador: {CMD} primeira-vez")
    print("\nTudo pronto." if not pend else "\nFalta:\n  - " + "\n  - ".join(pend))
    return 0 if not pend else 1


def _pedir_usuario(padrao: str) -> str | None:
    while True:
        usuario = gu.svc.normalize_username(
            perguntar("Nome de usuário (3 a 32: letras minúsculas, números, . _ -)", padrao))
        if not usuario:
            return None
        if not gu.svc.USERNAME_RE.match(usuario):
            print("  Use 3 a 32 caracteres: letras minúsculas, números, ponto, hífen ou sublinhado.")
            continue
        db = _db()
        try:
            existe = db.query(gu.UserModel).filter(gu.UserModel.username == usuario).first() is not None
        finally:
            db.close()
        if existe:
            print(f"  Já existe o usuário '{usuario}'. Escolha outro nome.")
            continue
        return usuario


def _pedir_papel(padrao: str) -> str:
    while True:
        papel = perguntar(f"Papel ({' / '.join(ROLES)})", padrao).lower()
        if papel in ROLES:
            return papel
        print(f"  Escolha um destes: {', '.join(ROLES)}.")


def criar_usuario_interativo(papel: str | None = None, usuario_padrao: str = "") -> bool:
    """Cria um usuário perguntando tudo. papel definido = não pergunta o papel. Devolve True se criou."""
    usuario = _pedir_usuario(usuario_padrao)
    if not usuario:
        print("  Cancelado.")
        return False
    papel = papel or _pedir_papel("operador")
    nome = perguntar("Nome completo (opcional)") or None
    print("  A senha precisa de 8+ caracteres com maiúscula, minúscula, número e símbolo (ex.: ! @ #), sem conter\n"
          "  o nome de usuário e sem ser uma senha comum. Ela não aparece enquanto você digita.")
    for _ in range(3):
        db = _db()
        try:
            u = gu.criar(db, usuario, gu.pedir_senha(), papel, nome)
            print(f"  Usuário '{u.username}' criado ({u.role}).")
            return True
        except gu.Erro as e:
            print(f"  {e}")
        except (EOFError, KeyboardInterrupt):
            raise Sair() from None
        finally:
            db.close()
    print("  O usuário não foi criado.")
    return False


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
                linhas = gu.listar(db)
                print(f"  {'usuário':20s} {'papel':9s} nome" if linhas else "  (nenhum usuário)")
                print("\n".join(linhas)) if linhas else None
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
                    alvo = gu._user(db, u)
                    if alvo.role == "admin" and alvo.is_active and contar_admins(db) == 1:
                        print(f"  Atenção: '{alvo.username}' é o único administrador ativo; ninguém poderá "
                              "gerenciar o painel pela web.")
                    if not sim_nao(f"Desativar '{alvo.username}' e encerrar as sessões?", False):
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


def _pergunta_texto(pergunta: str, valor: str, tipo: str) -> str | None:
    """Pergunta um texto; '-' apaga. Devolve o novo valor ('' ou None = apagar)."""
    while True:
        r = perguntar(pergunta, valor)
        if r == APAGAR:
            return None
        if "${" in r:
            print("  O valor não pode conter ${...}.")
            continue
        if tipo in ("url", "origem") and r and not re.match(r"^https?://[^\s/]+", r):
            print("  Use um endereço que comece com http:// ou https://.")
            continue
        if tipo == "origem" and r:
            partes = [p.strip().rstrip("/") for p in r.split(",") if p.strip()]
            if not all(re.match(r"^https?://[^\s/]+$", p) for p in partes):
                print("  Só o endereço, sem caminho (ex.: https://painel.exemplo.br, não https://painel.exemplo.br/painel).")
                continue
            r = ",".join(partes)
        return r


def opcoes_interativo() -> None:
    if EM_DOCKER:
        print("No Docker, as opções ficam no .env do computador (vision-platform/services/inference-service/.env),\n"
              "que o docker compose lê. Depois de editar: docker compose up -d")
        return
    atual = ler_env()
    novas: dict[str, str | None] = {}
    print(f"\n== Opções principais (Enter mantém o valor entre colchetes; '{APAGAR}' apaga) ==")
    for chave, pergunta, tipo, ajuda in OPCOES:
        if ajuda:
            print(f"  {ajuda}")
        valor = atual.get(chave, "")
        if tipo == "bool":
            padrao = _bool_env(valor, bool(campos()[chave].default))
            novo: str | None = "true" if sim_nao(pergunta, padrao) else "false"
            efetivo: str | None = "true" if padrao else "false"
        elif tipo.startswith("choice:"):
            escolhas = tipo.split(":", 1)[1].split(",")
            efetivo = valor or escolhas[0]
            while True:
                novo = perguntar(f"{pergunta} ({'/'.join(escolhas)})", efetivo).lower()
                if novo in escolhas:
                    break
                print(f"  Escolha uma destas: {', '.join(escolhas)}.")
        elif tipo == "dir":
            efetivo = valor or None
            r = perguntar(pergunta, valor or str(gu.settings.__class__.model_fields[chave].default))
            if r == APAGAR or (not valor and r == str(campos()[chave].default)):
                novo = None
            elif valor and r == valor:
                novo = efetivo                  # Enter: mantém exatamente o que estava
            else:
                p = Path(r.strip('"').strip("'")).expanduser()
                p = (p if p.is_absolute() else gu.SERVICE / p).resolve()   # o serviço lê a partir da pasta dele
                if not p.is_dir():
                    print(f"  Aviso: a pasta {p} não existe (ainda).")
                novo = str(p)
        else:
            efetivo = valor or None
            novo = _pergunta_texto(pergunta, valor, tipo) or None
        if novo != efetivo:
            novas[chave] = novo
    if not novas:
        print("Nada mudou.")
        return
    # apagar um texto = valor vazio (o padrão desses campos já é vazio); apagar a pasta = volta ao padrão
    try:
        gravar_env({k: ("" if v is None and k != "VIDEOS_DIR" else v) for k, v in novas.items()})
    except ValueError as e:
        print(f"Nada foi gravado: {e}.")
        return
    print(f"Gravado em {ENV_FILE}: " + ", ".join(novas) + f". {REINICIAR}")


def set_cli(pares: list[str]) -> int:
    if EM_DOCKER:
        print("No Docker, edite o .env do computador e rode: docker compose up -d", file=sys.stderr)
        return 2
    if not pares:
        print("Use: set CHAVE=valor [CHAVE=valor ...]  (lista das opções: .env.example)", file=sys.stderr)
        return 2
    conhecidas = campos()
    alter: dict[str, str | None] = {}
    for p in pares:
        k, igual, v = p.partition("=")
        k = k.strip().upper()
        if not KEY_RE.match(k):
            print(f"Chave inválida: {k!r}", file=sys.stderr)
            return 2
        if k not in conhecidas:
            print(f"Opção desconhecida: {k}. Veja a lista em vision-platform/services/inference-service/.env.example",
                  file=sys.stderr)
            return 2
        sensivel = bool(SENSIVEL_RE.search(k))
        if igual and sensivel and v:
            print(f"Não passe {k} na linha de comando (fica no histórico). Use: set {k}  (o valor é pedido sem "
                  "aparecer)", file=sys.stderr)
            return 2
        if not igual:
            try:
                v = getpass.getpass(f"{k}: ") if sensivel else input(f"{k}: ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 130
        if v == APAGAR:                     # CHAVE=- : comenta a chave e volta ao padrão do serviço
            alter[k] = None
            continue
        try:
            alter[k] = validar(k, v)
        except ValueError as e:
            print(f"Erro: {e}", file=sys.stderr)
            return 2
        if k in DEFINIDAS_PELO_START:
            print(f"Aviso: o start.sh/start.ps1 definem {k} quando ele não está no ambiente, e isso vence o .env. "
                  f"Para trocar, defina antes de iniciar (ex.: {k}=... ./start.sh).")
    try:
        gravar_env(alter)
    except ValueError as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 2
    print(f"Gravado em {ENV_FILE}: {', '.join(alter)}. {REINICIAR}")
    return 0


def modelos() -> int:
    import download_models as dm
    if EM_DOCKER:
        r = dm.main(["--check"])
        if r:
            print("\nNo Docker, baixe no computador (a pasta models_local/ é montada no contêiner):\n"
                  "  python3 scripts/download_models.py   # Windows: py scripts\\download_models.py")
        return r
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
        tem_admin = criar_usuario_interativo("admin", "admin")
    if not EM_DOCKER and sim_nao("Quer revisar as opções principais agora (cadastro aberto, /demo, vídeos...)?", False):
        opcoes_interativo()
    if not tem_admin:
        print(f"\nO administrador não foi criado. Tente de novo: {CMD} primeira-vez")
        return 1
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
    if a.pares and a.comando != "set":
        ap.error("CHAVE=valor só com o comando 'set'")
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
    except (Sair, KeyboardInterrupt):
        print("\nSaindo.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
