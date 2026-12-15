"""scripts/configurar.py e scripts/gerenciar_usuarios.py: assistente de configuração pelo terminal."""

import os
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import configurar as cfg  # noqa: E402
import gerenciar_usuarios as gu  # noqa: E402
from infrastructure.database import database  # noqa: E402

SENHA = "Painel#Seguro9"


@pytest.fixture
def banco(monkeypatch, tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'cfg.db'}", connect_args={"check_same_thread": False})
    database.Base.metadata.create_all(bind=eng)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    monkeypatch.setattr(gu, "SessionLocal", factory)
    monkeypatch.setattr(gu, "preparar_banco", lambda: None)
    return factory


@pytest.fixture
def env(monkeypatch, tmp_path):
    exemplo = tmp_path / ".env.example"
    exemplo.write_text("# comentário\nDEMO_ENABLED=true\n# VIDEOS_DIR=/caminho\nLOG_LEVEL=INFO\n", encoding="utf-8")
    alvo = tmp_path / ".env"
    monkeypatch.setattr(cfg, "ENV_FILE", alvo)
    monkeypatch.setattr(cfg, "ENV_EXAMPLE", exemplo)
    monkeypatch.setattr(cfg, "EM_DOCKER", False)
    # gravar_env usa os padrões dos argumentos: reaponta para os arquivos do teste
    orig = cfg.gravar_env
    monkeypatch.setattr(cfg, "gravar_env", lambda alt, path=alvo, exemplo=exemplo: orig(alt, path, exemplo))
    monkeypatch.setattr(cfg, "ler_env", lambda path=alvo, _o=cfg.ler_env: _o(path))
    return alvo


def respostas(monkeypatch, *linhas, senhas=()):
    it = iter(linhas)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
    s = iter(senhas)
    monkeypatch.setattr(gu.getpass, "getpass", lambda prompt="": next(s))


# ── .env ──────────────────────────────────────────────────────────────────────

def test_gravar_env_cria_a_partir_do_exemplo_e_mantem_comentarios(env):
    cfg.gravar_env({"DEMO_ENABLED": "false", "VIDEOS_DIR": "/meus videos", "SURVEY_URL": "https://x.exemplo/f"})
    texto = env.read_text(encoding="utf-8")
    assert "# comentário" in texto and "LOG_LEVEL=INFO" in texto
    assert "DEMO_ENABLED=false" in texto and "DEMO_ENABLED=true" not in texto
    assert "VIDEOS_DIR='/meus videos'" in texto and "# VIDEOS_DIR" not in texto   # descomentou a linha de exemplo
    assert texto.rstrip().endswith("SURVEY_URL=https://x.exemplo/f")
    assert cfg.ler_env()["VIDEOS_DIR"] == "/meus videos"
    if os.name != "nt":
        assert (env.stat().st_mode & 0o777) == 0o600


@pytest.mark.parametrize("alt", [{"demo": "x"}, {"DEMO_ENABLED": "a\nAUTH_ENABLED=false"}, {"A=B": "1"},
                                 {"SURVEY_URL": "x${HOME}"}])
def test_gravar_env_recusa_chave_ou_valor_perigoso(env, alt):
    with pytest.raises(ValueError):
        cfg.gravar_env(alt)


def test_set_pela_linha_de_comando(env, capsys):
    assert cfg.main(["set", "demo_enabled=false", "LIVE_PHONE=true"]) == 0
    assert cfg.ler_env()["DEMO_ENABLED"] == "false" and cfg.ler_env()["LIVE_PHONE"] == "true"
    assert cfg.main(["set", "INVENTADA_XYZ=1"]) == 2
    assert "Opção desconhecida" in capsys.readouterr().err
    assert cfg.main(["set"]) == 2


def test_set_no_docker_orienta_e_nao_grava(env, monkeypatch, capsys):
    monkeypatch.setattr(cfg, "EM_DOCKER", True)
    assert cfg.main(["set", "DEMO_ENABLED=false"]) == 2
    assert not env.exists() and "docker compose" in capsys.readouterr().err


def test_opcoes_interativo_grava_so_o_que_mudou(env, monkeypatch, tmp_path):
    env.write_text("AUTH_SIGNUP_ENABLED=true\nDEMO_ENABLED=true\n", encoding="utf-8")
    pasta = tmp_path / "videos"
    pasta.mkdir()
    # cadastro, demo, vídeos, dispositivo (inválido e depois cpu), celular, origens, questionário
    respostas(monkeypatch, "n", "", str(pasta), "gpu", "cpu", "", "", "")   # Enter = mantém
    cfg.opcoes_interativo()
    e = cfg.ler_env()
    assert e["AUTH_SIGNUP_ENABLED"] == "false" and e["DEMO_ENABLED"] == "true"
    assert e["VIDEOS_DIR"] == str(pasta) and e["INFERENCE_DEVICE"] == "cpu"
    assert "LIVE_PHONE" not in e   # ficou no padrão: não é gravado
    assert "SURVEY_URL" not in e


def test_opcoes_sem_env_nao_grava_padroes_nao_alterados(env, monkeypatch, capsys):
    env.unlink(missing_ok=True)
    respostas(monkeypatch, "", "", "", "", "", "", "")       # Enter em tudo
    cfg.opcoes_interativo()
    assert "Nada mudou." in capsys.readouterr().out and not env.exists()


# ── usuários ──────────────────────────────────────────────────────────────────

def test_primeira_vez_cria_o_administrador(banco, env, monkeypatch, capsys):
    respostas(monkeypatch, "", "Ana Admin", "n", senhas=[SENHA, SENHA])   # usuário padrão; papel fixo (admin)
    assert cfg.main(["primeira-vez"]) == 0
    db = banco()
    u = db.query(gu.UserModel).one()
    assert (u.username, u.role, u.full_name) == ("admin", "admin", "Ana Admin")
    assert u.password_hash != SENHA
    db.close()
    # segunda vez: já tem administrador, não pergunta usuário
    respostas(monkeypatch, "n")
    assert cfg.main(["primeira-vez"]) == 0
    assert "Já existe um administrador" in capsys.readouterr().out


def test_senha_fraca_pede_de_novo(banco, monkeypatch, capsys):
    respostas(monkeypatch, "maria", "operador", "", senhas=["123", "123", SENHA, SENHA])
    cfg.criar_usuario_interativo()
    assert "Senha fraca" in capsys.readouterr().out
    assert banco().query(gu.UserModel).filter_by(username="maria").count() == 1


def test_menu_de_usuarios_redefine_desbloqueia_e_desativa(banco, monkeypatch, capsys):
    db = banco()
    gu.criar(db, "joao", SENHA, "leitor")
    db.close()
    respostas(monkeypatch, "1", "3", "joao", "4", "joao", "5", "joao", "s", "6", "joao", "3", "ninguem", "0")
    cfg.menu_usuarios()
    out = capsys.readouterr().out
    assert "joao" in out and "Senha provisória:" in out and "Desbloqueado." in out
    assert "Desativado." in out and "Reativado." in out and "não existe" in out
    u = banco().query(gu.UserModel).filter_by(username="joao").one()
    assert u.is_active and u.must_change_password


def test_ctrl_d_sai_sem_traceback(banco, env, monkeypatch):
    def eof(prompt=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", eof)
    assert cfg.main([]) == 130


def test_status_aponta_o_que_falta(banco, env, monkeypatch, capsys):
    import download_models as dm
    monkeypatch.setattr(dm, "is_ok", lambda path, entry: False)
    assert cfg.main(["status"]) == 1
    out = capsys.readouterr().out
    assert "FALTA" in out and "criar o administrador" in out and "baixar os modelos" in out
    db = banco()
    gu.criar(db, "chefe", SENHA, "admin")
    db.close()
    monkeypatch.setattr(dm, "is_ok", lambda path, entry: True)
    assert cfg.main(["status"]) == 0
    assert "Tudo pronto." in capsys.readouterr().out


def test_gerenciar_usuarios_linha_de_comando(banco, monkeypatch, capsys):
    monkeypatch.setattr(gu.getpass, "getpass", lambda prompt="": SENHA)
    monkeypatch.setattr(sys, "argv", ["gerenciar_usuarios.py", "criar", "bia", "--papel", "operador"])
    gu.main()
    monkeypatch.setattr(sys, "argv", ["gerenciar_usuarios.py", "listar"])
    gu.main()
    assert "bia" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["gerenciar_usuarios.py", "desbloquear", "nao-existe"])
    with pytest.raises(SystemExit, match="não existe"):
        gu.main()


# ── achados das revisões ──────────────────────────────────────────────────────

@pytest.mark.parametrize("valor", [r"C:\Users\Joao Silva\videos\testes", r"C:\novos\tcc", "a#b c", "it's 'x'",
                                   "abc$HOME", r"\\servidor\pasta\ ", "https://a.exemplo,https://b.exemplo"])
def test_valor_gravado_volta_igual_pelo_leitor_do_servico(env, valor):
    from dotenv import dotenv_values
    cfg.gravar_env({"VIDEOS_DIR": valor})
    assert dotenv_values(env)["VIDEOS_DIR"] == valor


def test_chave_duplicada_troca_todas(env):
    from dotenv import dotenv_values
    env.write_text("DEMO_ENABLED=true\n# x\nexport DEMO_ENABLED=true\n", encoding="utf-8")
    cfg.gravar_env({"DEMO_ENABLED": "false"})
    assert dotenv_values(env)["DEMO_ENABLED"] == "false"


def test_reescrita_mantem_permissao(env):
    env.write_text("LOG_LEVEL=INFO\n", encoding="utf-8")
    if os.name != "nt":
        env.chmod(0o640)
    cfg.gravar_env({"LOG_LEVEL": "DEBUG"})
    if os.name != "nt":
        assert (env.stat().st_mode & 0o777) == 0o640
    assert [p.name for p in env.parent.glob(".env.*")] == [".env.example"]   # sem temporário sobrando


@pytest.mark.parametrize("par, erro", [("DEMO_ENABLED=talvez", "sim/não"), ("AUTH_MAX_FAILED=muitos", "inválido"),
                                       ("PROXY_SECRET=abc", "linha de comando")])
def test_set_valida_antes_de_gravar(env, capsys, par, erro):
    assert cfg.main(["set", par]) == 2
    assert erro in capsys.readouterr().err and not env.exists()


def test_set_normaliza_sim_nao_e_avisa_do_start(env, capsys):
    assert cfg.main(["set", "DEMO_ENABLED=não", "AUTH_SIGNUP_ENABLED=sim", "SQLITE_PATH=/x/y.db"]) == 0
    e = cfg.ler_env()
    assert e["DEMO_ENABLED"] == "false" and e["AUTH_SIGNUP_ENABLED"] == "true"
    assert "start.sh/start.ps1 definem SQLITE_PATH" in capsys.readouterr().out


def test_set_segredo_pede_sem_eco(env, monkeypatch):
    monkeypatch.setattr(cfg.getpass, "getpass", lambda prompt="": "s3gredo-longo")
    assert cfg.main(["set", "PROXY_SECRET"]) == 0
    assert cfg.ler_env()["PROXY_SECRET"] == "s3gredo-longo"


def test_pares_fora_do_set_da_erro(env):
    with pytest.raises(SystemExit):
        cfg.main(["status", "X=1"])


def test_nome_invalido_pergunta_de_novo_antes_da_senha(banco, monkeypatch, capsys):
    respostas(monkeypatch, "Jo", "jo silva", "jo.silva", "leitor", "", senhas=[SENHA, SENHA])
    assert cfg.criar_usuario_interativo() is True
    out = capsys.readouterr().out
    assert out.count("Use 3 a 32 caracteres") == 2
    assert banco().query(gu.UserModel).filter_by(username="jo.silva", role="leitor").count() == 1


def test_papel_invalido_pergunta_de_novo(banco, monkeypatch, capsys):
    respostas(monkeypatch, "ana", "administrador", "admin", "", senhas=[SENHA, SENHA])
    assert cfg.criar_usuario_interativo() is True
    assert "Escolha um destes" in capsys.readouterr().out


def test_primeira_vez_sem_admin_devolve_1(banco, env, monkeypatch, capsys):
    respostas(monkeypatch, "", "", "n", senhas=["fraca"] * 6)
    assert cfg.main(["primeira-vez"]) == 1
    assert "não foi criado" in capsys.readouterr().out


def test_opcoes_apaga_com_traco_e_valida_endereco(env, monkeypatch, capsys):
    env.write_text("SURVEY_URL=https://forms.exemplo/x\nAUTH_ALLOWED_ORIGINS=https://a.exemplo\n", encoding="utf-8")
    # cadastro, demo, vídeos, dispositivo, celular, origem (com caminho -> de novo -> mantém), questionário (apaga)
    respostas(monkeypatch, "", "", "", "", "", "https://a.exemplo/painel", "nao-url", "", "-")
    cfg.opcoes_interativo()
    out = capsys.readouterr().out
    assert "sem caminho" in out and "http:// ou https://" in out
    e = cfg.ler_env()
    assert e["SURVEY_URL"] == "" and e["AUTH_ALLOWED_ORIGINS"] == "https://a.exemplo"


def test_desativar_unico_admin_avisa(banco, monkeypatch, capsys):
    db = banco()
    gu.criar(db, "chefe", SENHA, "admin")
    db.close()
    respostas(monkeypatch, "5", "chefe", "n", "0")
    cfg.menu_usuarios()
    assert "único administrador ativo" in capsys.readouterr().out
    assert banco().query(gu.UserModel).filter_by(username="chefe").one().is_active


def test_modelos_no_docker_so_confere(monkeypatch, capsys):
    import download_models as dm
    chamadas = []
    monkeypatch.setattr(dm, "main", lambda argv: chamadas.append(argv) or 1)
    monkeypatch.setattr(cfg, "EM_DOCKER", True)
    assert cfg.modelos() == 1
    assert chamadas == [["--check"]] and "no computador" in capsys.readouterr().out


# ── segunda revisão ───────────────────────────────────────────────────────────

def test_set_aceita_listas_em_json_e_optional_bool(env):
    assert cfg.main(["set", "PHONE_CLASS_IDS=[0,67]", "AUTH_COOKIE_SECURE=sim"]) == 0
    e = cfg.ler_env()
    assert e["PHONE_CLASS_IDS"] == "[0,67]" and e["AUTH_COOKIE_SECURE"] == "true"
    assert cfg.main(["set", "PHONE_CLASS_IDS=0,67"]) == 2


def test_set_traco_volta_ao_padrao(env):
    assert cfg.main(["set", "AUTH_COOKIE_SECURE=true"]) == 0
    assert cfg.main(["set", "AUTH_COOKIE_SECURE=-"]) == 0
    assert "AUTH_COOKIE_SECURE" not in cfg.ler_env()
    assert "# AUTH_COOKIE_SECURE=true" in env.read_text(encoding="utf-8")


def test_enter_mantem_pasta_relativa_e_nova_relativa_usa_pasta_do_servico(env, monkeypatch):
    env.write_text("VIDEOS_DIR=meus_videos\n", encoding="utf-8")
    respostas(monkeypatch, "", "", "", "", "", "", "")
    cfg.opcoes_interativo()
    assert cfg.ler_env()["VIDEOS_DIR"] == "meus_videos"
    respostas(monkeypatch, "", "", "outros", "", "", "", "")
    cfg.opcoes_interativo()
    assert cfg.ler_env()["VIDEOS_DIR"] == str((gu.SERVICE / "outros").resolve())


def test_origens_confere_cada_item_e_recusa_chaves(env, monkeypatch, capsys):
    respostas(monkeypatch, "", "", "", "", "", "https://a.exemplo, foo", "https://a.exemplo, https://b.exemplo/",
              "x${HOME}", "")
    cfg.opcoes_interativo()
    out = capsys.readouterr().out
    assert "sem caminho" in out and "${...}" in out
    assert cfg.ler_env()["AUTH_ALLOWED_ORIGINS"] == "https://a.exemplo,https://b.exemplo"
