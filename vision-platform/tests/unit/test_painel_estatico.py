"""Coerência das páginas estáticas (painel e login) com o servidor."""

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from core import security  # noqa: E402

STATIC = os.path.join(os.path.dirname(__file__), "../../services/inference-service/static")
INDEX = open(os.path.join(STATIC, "index.html"), encoding="utf-8").read()
LOGIN = open(os.path.join(STATIC, "login.html"), encoding="utf-8").read()


def test_checklist_de_senha_usa_o_minimo_do_servidor():
    assert f"Pelo menos {security.PASSWORD_MIN_LEN} caracteres" in INDEX
    assert f"p.length >= {security.PASSWORD_MIN_LEN}" in INDEX
    assert f"let minLen = {security.PASSWORD_MIN_LEN};" in LOGIN


def test_checklist_cobre_cada_regra_do_servidor():
    for texto in ("Uma letra maiúscula", "Uma letra minúscula", "Um número", "Um símbolo"):
        assert texto in INDEX and texto in LOGIN
    # as mesmas regras do servidor batem com exemplos que a tela aceita/recusa
    assert security.password_problems("Correto#9") == []
    assert security.password_problems("correto#9")


def test_dialogos_centralizados_apesar_do_reset_global():
    assert "*, *::before, *::after { margin:0;" in INDEX
    assert re.search(r"\.auth-dlg \{ margin: auto; \}", INDEX)


def test_login_sem_regra_antiga():
    assert "cafe na praça" not in LOGIN and "Mínimo de 10" not in INDEX


def test_checklist_tem_a_mesma_lista_de_senhas_comuns_do_servidor():
    import json
    for pagina in (INDEX, LOGIN):
        m = re.search(r"const COMMON_PW = new Set\((\[.*?\])\);", pagina)
        assert m and set(json.loads(m.group(1))) == security._COMMON_BASES
        assert "Não contém o nome de usuário" in pagina and "Não é uma senha comum" in pagina