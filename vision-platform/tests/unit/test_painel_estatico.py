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


def test_ponto_do_mapa_abre_painel_dentro_do_mapa_e_nao_popup():
    # o popup antigo crescia para cima e era cortado pelo topo do mapa inclinado
    assert '<aside class="hot-panel" id="hot-panel" hidden' in INDEX
    assert re.search(r"\.hot-panel \{ position:absolute; left:10px; top:10px; bottom:10px;", INDEX)   # nunca maior que o mapa
    assert re.search(r"\.hp-body \{[^}]*overflow-y:auto", INDEX)                                    # rola por dentro
    assert "hotPopup" not in INDEX
    assert "e.key === 'Escape'" in INDEX and 'aria-label="Fechar" onclick="closeHotPanel()"' in INDEX


def test_abertura_do_mapa_sem_pulo():
    # relevo no estilo (não entra depois do load) e abertura de um movimento só, a partir da mesma área
    assert "terrain: { source: 'dem', exaggeration: 1.4 }," in INDEX and "setTerrain" not in INDEX
    assert "campusTour(false, true)" in INDEX
    assert "...(introPending ? { zoom: 15.5, pitch: 0, bearing: 0 } : {})" in INDEX
    assert "if (ok && !introSkipped) campusFinalView(0)" in INDEX


def test_painel_e_abertura_respeitam_a_pessoa():
    # pular/abrir um ponto antes da abertura começar cancela a abertura; atualização não apaga o painel aberto
    assert "if (!tourOn && introPending) { skipIntro();" in INDEX
    assert "else if (introPending) skipIntro();" in INDEX
    assert "if (hotKey(h) === panelKey) return;" in INDEX
    assert "if (my !== hotReq) return true;" in INDEX                  # resposta velha de filtro é descartada
    assert "duration: reduceMotion() ? 0 : 1000" in INDEX              # reduzir movimento: salta, não voa


def test_banca_nao_trata_coleta_encenada_como_real():
    # as gravações do TCC com celular são infrações encenadas: o painel não pode chamá-las de reais
    assert "gravações reais" not in INDEX
    assert "encenadas" in INDEX
    assert "function isStagedHot(h) { return String((h && h.camera_id) || '').startsWith('celular:'); }" in INDEX


def test_mapa_nao_aponta_gravacao_encenada_como_ponto_critico():
    assert "isStagedHot(h0) ? 'Mais detecções' : 'Mais infrações'" in INDEX
    assert "${isStagedHot(h0) ? ' · cenas encenadas' : ''}" in INDEX
    assert "pontos quentes\">Tour" not in INDEX and "termina nos locais com mais detecções" in INDEX
    # o tour do mapa usa a mesma regra nos dois caminhos (curto e completo)
    assert INDEX.count("isStagedHot(top) ? 'Mais detecções (cenas encenadas)'") == 2
    # texto mais longo no tour curto fica mais tempo na tela
    assert "endCampusTour(false); }, isStagedHot(top) ? 3500 : 2200);" in INDEX
    assert "`Onde há mais infrações: <b>" not in INDEX
