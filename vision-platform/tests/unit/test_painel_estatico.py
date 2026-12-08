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


def test_maplibre_com_sri_e_versao_fixa():
    js = re.search(r"maplibre-gl@([\d.]+)/dist/maplibre-gl\.js', '(sha384-[A-Za-z0-9+/=]+)'", INDEX)
    css = re.search(r"maplibre-gl@([\d.]+)/dist/maplibre-gl\.css', '(sha384-[A-Za-z0-9+/=]+)'", INDEX)
    assert js and css and js.group(1) == css.group(1)


def test_mapa_campus_presente_e_leitor_sem_botoes_de_escrita():
    for el in ('id="campus-card"', 'id="dlg-campus-pick"', 'id="cam-loc-bar"', 'id="video-loc"'):
        assert el in INDEX
    assert 'body[data-role="leitor"] .op-write { display: none !important; }' in INDEX


def test_login_sem_regra_antiga():
    assert "cafe na praça" not in LOGIN and "Mínimo de 10" not in INDEX


def test_checklist_tem_a_mesma_lista_de_senhas_comuns_do_servidor():
    import json
    for pagina in (INDEX, LOGIN):
        m = re.search(r"const COMMON_PW = new Set\((\[.*?\])\);", pagina)
        assert m and set(json.loads(m.group(1))) == security._COMMON_BASES
        assert "Não contém o nome de usuário" in pagina and "Não é uma senha comum" in pagina


def test_mapa_resiste_a_falhas_de_rede():
    # pontos/lista não esperam os tiles (evento 'load'); legenda acessada com checagem de null
    assert "loadCampusHotspots();                       // lista e totais não dependem do mapa" in INDEX
    assert "campusMap.once('style.load', ready)" in INDEX
    assert "document.getElementById('campus-legend-title').textContent" not in INDEX
    assert "maxzoom: 18" in INDEX        # z19 da Esri em Muzambinho é placeholder


def test_dialogo_de_local_acessivel():
    for campo in ('id="cp-cam"', 'id="cp-place"', 'id="cp-note"'):
        tag = re.search(r"<(?:input|select)[^>]*" + campo + r"[^>]*>", INDEX).group(0)
        assert "aria-label=" in tag
    assert 'class="campus-item"' in INDEX      # ranking navegável por teclado (button)
