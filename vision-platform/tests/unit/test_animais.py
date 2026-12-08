"""Regras de animais: cachorro sem tutor por perto e animal deixado sozinho no veículo."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "services", "inference-service"))

from domain.zone_rules import (  # noqa: E402
    ANIMAL_IN_VEHICLE, ANIMAL_LOOSE, ZoneRuleEngine, ZoneRuleParams, still_image_rules,
)
from infrastructure.detectors.coco_detector import CATEGORY_MAP, COCO_CLASSES  # noqa: E402

CARRO = [0.30, 0.40, 0.70, 0.80]
CAO_NO_CARRO = [0.45, 0.50, 0.55, 0.62]
CAO_NA_RUA = [0.10, 0.80, 0.16, 0.86]


def d(label, bbox, tid=None):
    x = {"label": label, "category": label, "bbox": bbox, "confidence": 0.9}
    if tid is not None:
        x["track_id"] = tid
    return x


def rodar(frames, params=None, segundos=1.0):
    eng = ZoneRuleEngine(params=params or ZoneRuleParams(animal_alone_s=10, animal_vehicle_s=20))
    eventos = []
    for i, dets in enumerate(frames):
        eventos += eng.update(dets, i, i * segundos)
    return eventos


def test_coco_inclui_cachorro_e_gato():
    assert COCO_CLASSES[16] == "dog" and COCO_CLASSES[15] == "cat"
    assert CATEGORY_MAP["dog"] == CATEGORY_MAP["cat"] == "animal"


def test_cachorro_sozinho_por_tempo_gera_alerta_uma_vez():
    ev = rodar([[d("dog", CAO_NA_RUA, 1)]] * 15)
    assert [e.category for e in ev] == [ANIMAL_LOOSE]


def test_cachorro_com_pessoa_por_perto_nao_gera():
    pessoa = d("person", [0.12, 0.60, 0.18, 0.86], 2)
    assert rodar([[d("dog", CAO_NA_RUA, 1), pessoa]] * 15) == []


def test_pessoa_que_aparece_zera_o_tempo():
    pessoa = d("person", [0.12, 0.60, 0.18, 0.86], 2)
    so = [d("dog", CAO_NA_RUA, 1)]
    frames = [so] * 8 + [so + [pessoa]] + [so] * 8         # nunca 10 s seguidos sem ninguém
    assert rodar(frames) == []


def test_gato_solto_nao_e_abandono():
    assert rodar([[d("cat", CAO_NA_RUA, 1)]] * 15) == []


def test_animal_sozinho_no_carro_parado():
    ev = rodar([[d("car", CARRO, 5), d("dog", CAO_NO_CARRO, 1)]] * 25)
    assert [e.category for e in ev] == [ANIMAL_IN_VEHICLE] and ev[0].detail["veiculo"] == "car"


def test_animal_no_carro_com_pessoa_ou_andando_nao_gera():
    motorista = d("person", [0.35, 0.45, 0.45, 0.75], 3)
    assert rodar([[d("car", CARRO, 5), d("dog", CAO_NO_CARRO, 1), motorista]] * 25) == []
    andando = [[d("car", [0.30 + 0.03 * i, 0.40, 0.70 + 0.03 * i, 0.80], 5),
                d("dog", [0.45 + 0.03 * i, 0.50, 0.55 + 0.03 * i, 0.62], 1)] for i in range(10)] * 3
    assert rodar(andando) == []


def test_camera_mexendo_zera_os_tempos():
    eng = ZoneRuleEngine(params=ZoneRuleParams(animal_alone_s=10))
    for i in range(8):
        eng.update([d("dog", CAO_NA_RUA, 1)], i, float(i))
    eng.update([d("dog", CAO_NA_RUA, 1)], 8, 8.0, camera_stable=False)
    assert all(not eng.update([d("dog", CAO_NA_RUA, 1)], i, float(i)) for i in range(9, 15))


def test_foto_animal_no_carro_e_cachorro_sozinho():
    out = still_image_rules([d("car", CARRO), d("dog", CAO_NO_CARRO)])
    assert [o["category"] for o in out] == [ANIMAL_IN_VEHICLE]
    out = still_image_rules([d("dog", CAO_NA_RUA)])
    assert [o["category"] for o in out] == [ANIMAL_LOOSE]
    assert still_image_rules([d("dog", CAO_NA_RUA), d("person", [0.12, 0.60, 0.18, 0.86])]) == []
    assert still_image_rules([d("car", CARRO), d("dog", CAO_NO_CARRO), d("person", [0.35, 0.45, 0.45, 0.75])]) == []


def test_cachorro_deitado_ao_lado_do_carro_nao_esta_no_carro():
    carro = [0.30, 0.40, 0.60, 0.70]
    no_chao = [0.40, 0.55, 0.50, 0.70]                  # base colada na base do carro (rodas/chão)
    assert [o["category"] for o in still_image_rules([d("car", carro), d("dog", no_chao)])] == [ANIMAL_LOOSE]
    ev = rodar([[d("car", carro, 5), d("dog", no_chao, 1)]] * 25)
    assert ANIMAL_IN_VEHICLE not in [e.category for e in ev]


def test_falha_de_deteccao_num_quadro_nao_zera_o_tempo():
    frames = []
    for i in range(25):
        f = [d("car", CARRO, 5)]
        if i % 5 != 4:                                   # cachorro some 1 quadro a cada 5
            f.append(d("dog", CAO_NO_CARRO, 1))
        if i % 7 == 6:
            f = [x for x in f if x["label"] != "car"]    # e o carro, de vez em quando
        frames.append(f)
    assert [e.category for e in rodar(frames)] == [ANIMAL_IN_VEHICLE]


def test_tempos_esquecidos_depois_da_tolerancia():
    eng = ZoneRuleEngine(params=ZoneRuleParams(animal_alone_s=10, animal_grace_s=3))
    for i in range(5):
        eng.update([d("dog", CAO_NA_RUA, 1)], i, float(i))
    eng.update([], 20, 20.0)
    assert eng._alone_since == {} and eng._seen_at == {}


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
