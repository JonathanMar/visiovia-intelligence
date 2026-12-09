"""Regras de animal em vídeo: abandono ao sair do veículo e animal solto em veículo andando."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "services", "inference-service"))

from domain.zone_rules import (  # noqa: E402
    ANIMAL_ABANDONED, ANIMAL_TRANSPORT, ZoneRuleEngine, ZoneRuleParams, still_image_rules,
)
from infrastructure.detectors.coco_detector import CATEGORY_MAP, COCO_CLASSES  # noqa: E402

CARRO = [0.30, 0.40, 0.60, 0.70]           # carro parado no meio-fio
NA_JANELA = [0.42, 0.45, 0.50, 0.55]       # animal visto pela janela
NA_CALCADA = [0.64, 0.62, 0.70, 0.70]      # animal na calçada, ao lado do carro
MOTORISTA = [0.60, 0.40, 0.66, 0.70]


def d(label, bbox, tid=None):
    x = {"label": label, "category": label, "bbox": bbox, "confidence": 0.9}
    if tid is not None:
        x["track_id"] = tid
    return x


def carro(dx=0.0):
    return d("car", [CARRO[0] + dx, CARRO[1], CARRO[2] + dx, CARRO[3]], 5)


def rodar(frames, params=None):
    eng = ZoneRuleEngine(params=params or ZoneRuleParams())
    ev = []
    for i, dets in enumerate(frames):
        ev += eng.update(dets, i, i * 0.5)          # 2 quadros por segundo
    return [e.category for e in ev]


def chegada():
    """Carro chega e para."""
    return [[carro(-0.3 + 0.1 * i)] for i in range(3)] + [[carro()]] * 4


def saida(extra):
    """Carro vai embora (andando para a direita até sair da imagem) e depois só sobra `extra`."""
    return [[carro(0.12 * i)] + extra for i in range(1, 6)] + [list(extra)] * 50


def test_coco_inclui_cachorro_e_gato():
    assert COCO_CLASSES[16] == "dog" and COCO_CLASSES[15] == "cat"
    assert CATEGORY_MAP["dog"] == CATEGORY_MAP["cat"] == "animal"


def test_desce_o_animal_e_o_carro_vai_embora_gera_abandono():
    cao = d("dog", NA_CALCADA, 1)
    frames = (chegada() + [[carro(), d("dog", NA_JANELA, 1)]] * 3      # cachorro dentro
              + [[carro(), cao, d("person", MOTORISTA, 2)]] * 4           # motorista desce com ele
              + [[carro(), cao]] * 3                                       # motorista volta ao carro
              + saida([cao]))
    assert rodar(frames) == [ANIMAL_ABANDONED]


def test_gato_que_surge_colado_no_carro_tambem_conta():
    gato, motorista = d("cat", NA_CALCADA, 1), d("person", MOTORISTA, 2)
    frames = chegada() + [[carro(), motorista]] * 3 + [[carro(), motorista, gato]] * 2 + [[carro(), gato]] * 3 \
        + saida([gato])
    assert rodar(frames) == [ANIMAL_ABANDONED]


def test_tutor_que_fica_com_o_animal_nao_gera():
    cao, dono = d("dog", NA_CALCADA, 1), d("person", MOTORISTA, 2)
    frames = chegada() + [[carro(), d("dog", NA_JANELA, 1)]] * 3 + [[carro(), cao, dono]] * 3 + saida([cao, dono])
    assert rodar(frames) == []


def test_animal_que_volta_para_o_carro_nao_gera():
    frames = (chegada() + [[carro(), d("dog", NA_CALCADA, 1)]] * 4 + [[carro(), d("dog", NA_JANELA, 1)]] * 3
              + [[carro(0.12 * i), d("dog", [NA_JANELA[0] + 0.12 * i, NA_JANELA[1], NA_JANELA[2] + 0.12 * i,
                                              NA_JANELA[3]], 1)] for i in range(1, 6)])
    assert ANIMAL_ABANDONED not in rodar(frames)


def test_cachorro_de_rua_que_passa_por_carro_estacionado_nao_gera():
    passando = [[carro(), d("dog", [0.95 - 0.04 * i, 0.62, 1.0 - 0.04 * i, 0.70], 1)] for i in range(8)]
    frames = chegada() + passando + saida([d("dog", NA_CALCADA, 1)])
    assert rodar(frames) == []


def test_carro_estacionado_ha_muito_tempo_nao_e_descida_recente():
    cao = d("dog", NA_CALCADA, 1)
    frames = chegada() + [[carro(), d("dog", NA_JANELA, 1)]] * 3 + [[carro(), cao]] * 20 + saida([cao])
    assert rodar(frames, ZoneRuleParams(animal_origin_s=5)) == []
    # carro já estacionado desde o início do vídeo (não chegou): cachorro dormindo que some e volta
    estacionado = [[carro()]] * 6 + [[carro(), d("dog", NA_CALCADA, 7)]] * 4 + saida([d("dog", NA_CALCADA, 7)])
    assert rodar(estacionado) == []


def test_cachorro_que_sai_de_tras_da_van_sem_ninguem_descer_nao_gera():
    frames = chegada() + [[carro()]] * 4 + [[carro(), d("dog", NA_CALCADA, 1)]] * 3 + saida([d("dog", NA_CALCADA, 1)])
    assert rodar(frames) == []


def test_troca_de_id_do_carro_parado_nao_e_ir_embora():
    cao = d("dog", NA_CALCADA, 1)
    outro_id = d("car", CARRO, 9)                      # mesmo carro, id novo depois de ficar encoberto
    frames = chegada() + [[carro(), d("dog", NA_JANELA, 1)]] * 3 + [[carro(), cao]] * 2 + [[outro_id, cao]] * 60
    assert rodar(frames) == []


def test_pessoa_que_fica_no_ponto_da_descida_nao_gera():
    cao, dono = d("dog", NA_CALCADA, 1), d("person", [0.50, 0.40, 0.56, 0.70], 2)
    frames = chegada() + [[carro(), d("dog", NA_JANELA, 1)]] * 3 + [[carro(), cao, dono]] * 3 \
        + [[carro(0.12 * i), cao, dono] for i in range(1, 6)] + [[cao]] * 50
    assert rodar(frames) == []


def test_pedestre_que_passa_rapido_nao_cancela_o_abandono():
    cao = d("dog", NA_CALCADA, 1)
    frames = chegada() + [[carro(), d("dog", NA_JANELA, 1)]] * 3 + [[carro(), cao]] * 2 + saida([cao])
    frames[25] = frames[25] + [d("person", [0.62, 0.45, 0.68, 0.70], 3)]   # 0,5 s perto
    assert rodar(frames) == [ANIMAL_ABANDONED]


def test_animal_na_janela_de_carro_andando_gera_transporte():
    frames = [[carro(-0.3 + 0.05 * i), d("dog", [NA_JANELA[0] - 0.3 + 0.05 * i, NA_JANELA[1],
                                               NA_JANELA[2] - 0.3 + 0.05 * i, NA_JANELA[3]], 1)] for i in range(10)]
    assert rodar(frames) == [ANIMAL_TRANSPORT]


def test_cachorro_parado_atras_de_carro_que_passa_nao_e_transporte():
    frames = [[carro(-0.3 + 0.05 * i), d("dog", NA_JANELA, 1)] for i in range(12)]
    assert rodar(frames) == []


def test_cachorro_no_colo_do_piloto_da_moto():
    frames = []
    for i in range(10):
        dx = 0.05 * i
        frames.append([d("motorcycle", [0.10 + dx, 0.55, 0.22 + dx, 0.80], 4),
                       d("person", [0.12 + dx, 0.30, 0.20 + dx, 0.70], 6),
                       d("dog", [0.13 + dx, 0.42, 0.19 + dx, 0.52], 1)])
    assert rodar(frames) == [ANIMAL_TRANSPORT]


def test_animal_em_carro_parado_ou_andando_ao_lado_nao_e_transporte():
    assert rodar([[carro(), d("dog", NA_JANELA, 1)]] * 12) == []
    ao_lado = [[carro(-0.3 + 0.05 * i), d("dog", [0.62 - 0.3 + 0.05 * i, 0.62, 0.68 - 0.3 + 0.05 * i, 0.70], 1)]
               for i in range(10)]
    assert ANIMAL_TRANSPORT not in rodar(ao_lado)


def test_camera_mexendo_zera_e_foto_nao_tem_regra_de_animal():
    eng = ZoneRuleEngine()
    cao = d("dog", NA_CALCADA, 1)
    for i, f in enumerate(chegada() + [[carro(), cao]] * 4):
        eng.update(f, i, i * 0.5)
    eng.update([carro(), cao], 50, 25.0, camera_stable=False)
    assert eng._origin == {}
    assert still_image_rules([d("car", CARRO), d("dog", NA_JANELA)]) == []
    assert still_image_rules([d("dog", NA_CALCADA)]) == []


def test_rastreador_nao_troca_id_entre_cachorro_e_carro():
    import api.live as live
    tr = live.CentroidTracker()
    carro = {"label": "car", "category": "vehicle", "bbox": [0.40, 0.40, 0.60, 0.60]}
    cao = {"label": "dog", "category": "animal", "bbox": [0.47, 0.45, 0.53, 0.55]}
    r = tr.update([dict(carro), dict(cao)], 1000, 1000, [0, 0.9, 1, 0.9], now=0.0)
    ids = {x["label"]: x["track_id"] for x in r}
    r = tr.update([dict(cao)], 1000, 1000, [0, 0.9, 1, 0.9], now=0.1)   # carro não detectado
    assert r[0]["track_id"] == ids["dog"]
    r = tr.update([dict(carro)], 1000, 1000, [0, 0.9, 1, 0.9], now=0.2)  # cachorro não detectado
    assert r[0]["track_id"] == ids["car"]


def test_animais_nao_vao_para_o_banco(monkeypatch, tmp_path):
    import numpy as np
    import api.upload as up
    from core.settings import settings

    class Det:
        def detect(self, frame):
            return [{"label": "dog", "category": "animal", "confidence": 0.9, "bbox": [0.1, 0.1, 0.2, 0.2]},
                    {"label": "car", "category": "vehicle", "confidence": 0.9, "bbox": [0.5, 0.5, 0.9, 0.9]}]

    guardados = []

    class FakeDB:
        def add(self, m):
            guardados.append(m)

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(up, "_get_coco_detector", lambda: Det())
    monkeypatch.setattr(up, "SessionLocal", lambda: FakeDB())
    monkeypatch.setattr(settings, "FRAMES_DIR", str(tmp_path))
    up.process_image_frame(np.zeros((100, 100, 3), np.uint8), "cam", save_frames=False)
    assert [g.category for g in guardados] == ["vehicle"]


# ── Simulação de câmera de segurança da demo (mesmo motor de regras) ─────────

def test_simulacao_abandono_gera_alerta_so_depois_do_tempo_sozinho():
    from domain.animal_sim import run as simulate
    r = simulate("abandono")
    assert [e["categoria"] for e in r["eventos"]] == [ANIMAL_ABANDONED]
    ev = r["eventos"][0]
    assert ev["segundos"] >= ZoneRuleParams().animal_abandon_s
    antes = [f for f in r["quadros"] if f["t"] < ev["tempo_s"]]
    assert not any(f["alert"] for f in antes) and r["quadros"][-1]["alert"]
    etapas = [f["stage"] for f in r["quadros"]]
    assert {2, 3, 4, 5} <= set(etapas)                # dentro, desceu, sozinho, alerta
    assert any(f["falha"] for f in r["quadros"])       # o detector falha às vezes e a regra aguenta


def test_simulacao_tutor_que_fica_nao_gera_alerta():
    from domain.animal_sim import run as simulate
    r = simulate("tutor")
    assert r["eventos"] == [] and r["esperado"] is None
    assert r["quadros"][-1]["stage"] == -1


def test_simulacao_transporte_gera_alerta_de_animal_solto():
    from domain.animal_sim import run as simulate
    r = simulate("transporte")
    assert [e["categoria"] for e in r["eventos"]] == [ANIMAL_TRANSPORT]


def test_simulacao_caixas_normalizadas():
    from domain.animal_sim import SCENES, run as simulate
    for cena in SCENES:
        for f in simulate(cena)["quadros"]:
            for o in f["objs"]:
                assert o["bbox"][0] < o["bbox"][2] and o["bbox"][1] < o["bbox"][3]
