"""Avanço do sinal vermelho: leitura do semáforo na imagem e regra da linha red_light."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))

from domain.traffic_light import GREEN, RED, UNKNOWN, LightState, light_color  # noqa: E402
from domain.zone_rules import RED_LIGHT, RuleLine, ZoneRuleEngine, ZoneRuleParams  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
# Recortes (320×100) de dois quadros reais da câmera pública de Tubarão, à noite
A = (0.1375, 0.30, 0.196875, 0.70)     # semáforo da rua da direita
B = (0.76875, 0.32, 0.825, 0.68)       # semáforo da rua da esquerda


@pytest.mark.parametrize("arq, esperado_a, esperado_b", [
    ("semaforo_noite_a_verde_b_vermelho.jpg", GREEN, RED),
    ("semaforo_noite_a_vermelho_b_verde.jpg", RED, GREEN),
])
def test_leitura_em_quadros_reais(arq, esperado_a, esperado_b):
    img = cv2.imread(os.path.join(FIX, arq))
    assert light_color(img, A) == esperado_a
    assert light_color(img, B) == esperado_b


def test_apagado_e_desconhecido_e_caixa_fora_da_imagem():
    preto = np.zeros((100, 100, 3), np.uint8)
    assert light_color(preto, (0.1, 0.1, 0.3, 0.3)) == UNKNOWN
    assert light_color(preto, (0.99, 0.99, 1.0, 1.0)) == UNKNOWN


def test_estado_exige_confirmacao_e_marca_inicio_do_vermelho():
    st = LightState(confirm=3)
    for i, c in enumerate([GREEN] * 3 + [RED] + [GREEN] + [RED] * 3):
        st.update(c, i * 0.1)
    assert st.state == RED and st.red_since == pytest.approx(0.5)   # o vermelho isolado não contou
    assert st.red_for(1.5) == pytest.approx(1.0)


def veh(tid, fx, fy):
    return {"track_id": tid, "label": "car", "bbox": [fx - 0.05, fy - 0.1, fx + 0.05, fy]}


def _engine(**kw):
    ln = RuleLine("semáforo 1", "red_light", ((0.2, 0.5), (0.8, 0.5)), "descendo", light=(0.1, 0.1, 0.12, 0.15))
    return ZoneRuleEngine(lines=[ln], params=ZoneRuleParams(**kw))


def _drive(eng, cores, t0=0.0, tid=1):
    """Carro descendo do y=0,40 ao 0,60 (cruza no 5º quadro) com a cor do semáforo por quadro."""
    evs = []
    for i, c in enumerate(cores):
        y = 0.40 + 0.04 * max(0, i - (len(cores) - 10))
        evs += eng.update([veh(tid, 0.5, y)], i, t0 + i * 0.1, light_colors={"semáforo 1": c})
    return evs


def test_cruzar_no_vermelho_dispara():
    evs = _drive(_engine(), [RED] * 30)
    assert [e.category for e in evs] == [RED_LIGHT]
    assert evs[0].detail["vermelho_ha_s"] >= 1.0


def test_cruzar_no_verde_amarelo_ou_desconhecido_nao_dispara():
    for c in (GREEN, "yellow", UNKNOWN):
        assert _drive(_engine(), [c] * 30) == []


def test_vermelho_recem_aceso_tem_tolerancia():
    # verde até 0,5 s antes do cruzamento: quem entrou no fim do amarelo não é acusado
    cores = [GREEN] * 20 + [RED] * 10
    assert _drive(_engine(), cores) == []


def test_sentido_contrario_nao_dispara():
    eng = _engine()
    evs = []
    for i in range(30):
        y = 0.60 - 0.04 * max(0, i - 20)
        evs += eng.update([veh(1, 0.5, y)], i, i * 0.1, light_colors={"semáforo 1": RED})
    assert evs == []


def test_linha_de_semaforo_exige_caixa():
    with pytest.raises(ValueError):
        RuleLine("s", "red_light", ((0.2, 0.5), (0.8, 0.5)), "descendo")       # sem caixa
    with pytest.raises(ValueError):
        RuleLine("s", "red_light", ((0.2, 0.5), (0.8, 0.5)), light=(0.1, 0.1, 0.12, 0.15))   # sem sentido
    with pytest.raises(ValueError):
        RuleLine("s", "red_light", ((0.2, 0.5), (0.8, 0.5)), "descendo", light=(0.1, 0.1, 0.101, 0.15))  # fina
    with pytest.raises(ValueError):
        RuleLine("s", "red_light", ((0.2, 0.5), (0.8, 0.5)), "descendo", light=(0.0, 0.0, 0.5, 0.5))   # grande
    with pytest.raises(ValueError):
        RuleLine("s", "stop", ((0.2, 0.5), (0.8, 0.5)), light=(0.1, 0.1, 0.12, 0.15))
    ln = RuleLine.from_dict({"name": "s", "kind": "red_light", "points": [[0.2, 0.5], [0.8, 0.5]],
                             "direction": "descendo", "light": [0.1, 0.1, 0.12, 0.15]})
    assert RuleLine.from_dict(ln.as_dict()) == ln


def test_le_semaforo_do_quadro_quando_nao_ha_cor_simulada():
    img = cv2.imread(os.path.join(FIX, "semaforo_noite_a_vermelho_b_verde.jpg"))
    ln = RuleLine("A", "red_light", ((0.2, 0.5), (0.8, 0.5)), "descendo", light=A)
    eng = ZoneRuleEngine(lines=[ln])
    for i in range(3):
        eng.update([], i, i * 0.1, frame=img)
    assert eng.light_states() == {"A": RED}
    eng.update([], 3, 0.3, camera_stable=False)          # câmera mexeu: leitura recomeça
    assert eng.light_states() == {"A": UNKNOWN}


@pytest.mark.parametrize("hue, esperado", [(2, RED), (175, RED), (9, "yellow"), (88, GREEN)])
def test_tom_do_amarelo_nao_vira_vermelho(hue, esperado):
    hsv = np.zeros((20, 20, 3), np.uint8)
    hsv[5:15, 5:15] = (hue, 220, 230)                  # lâmpada acesa (tom do OpenCV, 0-179)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert light_color(img, (0.0, 0.0, 1.0, 1.0)) == esperado


def test_cruzar_no_primeiro_quadro_do_verde_nao_dispara():
    # vermelho por 5 s; abre o verde e o carro cruza logo no 2º quadro (estado suavizado ainda "red")
    eng = _engine()
    evs = []
    for i in range(60):
        cor = RED if i < 50 else GREEN
        y = 0.40 if i < 50 else 0.40 + 0.1 * (i - 50)
        evs += eng.update([veh(1, 0.5, y)], i, i * 0.1, light_colors={"semáforo 1": cor})
    assert evs == []


def test_transmissao_travada_zera_leitura_do_semaforo():
    eng = _engine()
    for i in range(50):
        eng.update([veh(1, 0.5, 0.40)], i, i * 0.1, light_colors={"semáforo 1": RED})
    # 60 s sem quadros; volta com vermelho e o carro já cruzando: o vermelho ainda não tem 1 s de leitura
    evs = []
    for k, y in enumerate((0.45, 0.50, 0.55, 0.60)):
        evs += eng.update([veh(1, 0.5, y)], 50 + k, 65.0 + k * 0.1, light_colors={"semáforo 1": RED})
    assert evs == []


def test_vermelho_vale_o_do_instante_do_cruzamento():
    # cruza no vermelho e o sinal abre antes de confirmar: ainda é avanço do vermelho
    cores = [RED] * 25 + [GREEN] * 5
    assert [e.category for e in _drive(_engine(), cores)] == [RED_LIGHT]
    # vermelho mais curto que a tolerância: não conta
    assert _drive(_engine(), [GREEN] * 15 + [RED] * 15) == []
