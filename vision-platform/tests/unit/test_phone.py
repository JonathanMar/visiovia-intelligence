"""Celular ao volante: vista frontal, para-brisa, lado do motorista e votação."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "services", "inference-service"))

from domain.phone_rules import (  # noqa: E402
    PhoneParams, PhoneTrack, driver_half, phone_in_driver_hand, view_of, windshield_box,
)
from infrastructure.detectors.phone_live import LivePhoneChecker, yolo_person_phone  # noqa: E402

P = PhoneParams()
REGION = [0.0, 0.0, 200.0, 100.0]                 # recorte do para-brisa (pixels)
DRIVER = [120.0, 10.0, 180.0, 100.0]              # metade direita = lado do motorista (vista frontal)
PASSENGER = [20.0, 10.0, 80.0, 100.0]


def test_vista_pelo_crescimento_da_caixa():
    assert view_of([(0.0, 0.20, 0.6), (1.2, 0.26, 0.7)], P) == "frente"      # aproximando-se
    assert view_of([(0.0, 0.26, 0.7), (1.2, 0.20, 0.6)], P) == "traseira"    # afastando-se
    assert view_of([(0.0, 0.20, 0.6), (1.2, 0.205, 0.6)], P) == "lado"       # cruzando
    assert view_of([(0.0, 0.20, 0.6), (0.4, 0.30, 0.7)], P) == "?"           # histórico curto


def test_motorista_fica_a_direita_na_vista_frontal_no_brasil():
    x1, _, x2, _ = driver_half(REGION, "left")
    assert x1 < 100 < x2 and x2 == 200
    x1, _, x2, _ = driver_half(REGION, "right")      # país com volante à direita
    assert x1 == 0 and x2 > 100


def test_para_brisa_e_a_faixa_de_cima_do_carro():
    ws = windshield_box([0.2, 0.4, 0.6, 0.8], P)
    assert ws[1] == 0.4 and abs(ws[3] - (0.4 + 0.55 * 0.4)) < 1e-9


def test_celular_na_mao_do_motorista():
    assert phone_in_driver_hand(REGION, [DRIVER], [[150, 30, 160, 45]], P)


def test_celular_do_passageiro_nao_conta():
    assert not phone_in_driver_hand(REGION, [PASSENGER], [[40, 30, 50, 45]], P)
    assert not phone_in_driver_hand(REGION, [DRIVER, PASSENGER], [[40, 30, 50, 45]], P)


def test_celular_no_suporte_do_painel_nao_conta():
    assert not phone_in_driver_hand(REGION, [DRIVER], [[150, 88, 160, 98]], P)


def test_sem_motorista_visivel_nao_decide():
    assert not phone_in_driver_hand(REGION, [], [[150, 30, 160, 45]], P)


def test_votacao_exige_varias_observacoes():
    tr = PhoneTrack()
    assert [tr.vote(v, P) for v in (True, False, True)] == [False, False, False]
    assert tr.vote(True, P) is True                  # 3 positivas em 4
    assert tr.vote(True, P) is False                 # só uma vez por carro
    tr2 = PhoneTrack()
    for _ in range(10):
        tr2.vote(False, P)
    assert not any(tr2.vote(v, P) for v in (True, True, True))   # 3 em 13 < 30%


def test_leitura_da_saida_yolo():
    out = np.zeros((1, 84, 3), np.float32)
    out[0, :4, 0] = [100, 100, 40, 80]; out[0, 4, 0] = 0.9                 # pessoa
    out[0, :4, 1] = [110, 90, 10, 20]; out[0, 4 + 67, 1] = 0.6             # celular
    out[0, :4, 2] = [300, 300, 10, 10]; out[0, 4 + 67, 2] = 0.1            # abaixo do limiar
    persons, phones = yolo_person_phone([out], 0, 67, 0.25)
    assert persons == [[80.0, 60.0, 120.0, 140.0]] and phones == [[105.0, 80.0, 115.0, 100.0]]


# ── Verificador no laço do vídeo (modelo falso) ──────────────────────────────

class Fake:
    def __init__(self, persons, phones):
        self.persons, self.phones, self.calls = persons, phones, 0

    def __call__(self, crop):
        self.calls += 1
        h, w = crop.shape[:2]
        sc = lambda b: [b[0] * w / 200, b[1] * h / 100, b[2] * w / 200, b[3] * h / 100]   # noqa: E731
        return [sc(b) for b in self.persons], [sc(b) for b in self.phones]


def rodar(fake, grow=0.01, n=40, stable=True):
    chk = LivePhoneChecker(infer=fake, every_n=2, min_box_px=50)
    frame = np.zeros((720, 1280, 3), np.uint8)
    out = []
    for i in range(n):
        h = 0.30 + grow * i
        car = {"track_id": 7, "label": "car", "bbox": [0.3, 0.9 - h, 0.6, 0.9]}
        out += chk.update(frame, [car], i, i * 0.1, camera_stable=stable)
    return out, chk


def test_carro_vindo_com_motorista_ao_celular_gera_um_alerta():
    fake = Fake([DRIVER], [[150, 30, 160, 45]])
    out, chk = rodar(fake)
    assert len(out) == 1 and chk.counts() == {"com_celular": 1}


def test_carro_indo_embora_nao_e_verificado():
    fake = Fake([DRIVER], [[150, 30, 160, 45]])
    out, _ = rodar(fake, grow=-0.004)
    assert out == [] and fake.calls == 0


def test_passageiro_ao_celular_nao_gera_alerta():
    out, _ = rodar(Fake([PASSENGER], [[40, 30, 50, 45]]))
    assert out == []


def test_camera_mexendo_nao_avalia():
    fake = Fake([DRIVER], [[150, 30, 160, 45]])
    out, _ = rodar(fake, stable=False)
    assert out == [] and fake.calls == 0


def test_categoria_registrada_no_painel_e_relatorios():
    from api.model_metrics import CATEGORY_NAMES, MODELS, model_of
    from api.reporting import INFRACTIONS
    assert "phone_violation" in INFRACTIONS and CATEGORY_NAMES["phone_violation"] == "celular ao volante"
    assert model_of("phone-live", "phone_violation", "driver_phone") == "phone" and "phone" in MODELS


def test_desligado_por_padrao():
    from core.settings import settings
    assert settings.LIVE_PHONE is False


def test_laco_do_video_registra_um_celular_ao_volante(monkeypatch, tmp_path):
    """Integração com o laço real do Live (vídeo gravado), com detector e modelo falsos."""
    import cv2
    from api import live
    from core.settings import settings

    W, H, N = 320, 240, 30
    video = tmp_path / "frente.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W, H))
    rng = np.random.default_rng(1)
    bg = cv2.GaussianBlur((rng.random((H, W, 3)) * 255).astype(np.uint8), (5, 5), 0)
    for _ in range(N):
        wr.write(bg)
    wr.release()
    boxes = [[0.35, 0.9 - (0.25 + 0.02 * i), 0.65, 0.9] for i in range(N)]   # carro se aproxima

    class FakeDetector:
        session = object()
        calls = 0

        def detect(self, frame):
            b = boxes[min(FakeDetector.calls, N - 1)]
            FakeDetector.calls += 1
            return [{"label": "car", "category": "vehicle", "confidence": 0.9, "bbox": list(b)}]

    saved = []

    class FakeSession:
        def add(self, obj): saved.append(obj)
        def commit(self): pass
        def close(self): pass

    chk = LivePhoneChecker(infer=Fake([DRIVER], [[150, 30, 160, 45]]), every_n=2, min_box_px=10)
    monkeypatch.setattr(live, "_get_detector", lambda: FakeDetector())
    monkeypatch.setattr(settings, "VIDEO_REALTIME", False)
    monkeypatch.setattr(live, "SessionLocal", FakeSession)
    monkeypatch.setattr(live, "_make_helmet_checker", lambda: None)
    monkeypatch.setattr(live, "_make_seatbelt_checker", lambda: None)
    monkeypatch.setattr(live, "_make_phone_checker", lambda: chk)
    monkeypatch.setattr(live, "save_frame", lambda *a, **k: None)
    for k, v in {"running": True, "camera_id": "video:frente.mp4", "finished": False,
                 "line_coords": [0.0, 0.05, 1.0, 0.05], "line_events": [], "line_direction_counts": {},
                 "camera_unstable_ratio": 0.0, "allowed_direction": None, "wrong_way_count": 0}.items():
        monkeypatch.setitem(live._live_state, k, v)
    live._live_processing_loop(f"file:{video}", "video:frente.mp4")
    st = live._live_state
    assert st["phone_enabled"] is True and st["finished"] is True
    pv = [o for o in saved if o.category == "phone_violation"]
    assert len(pv) == 1 and pv[0].source_model == "phone-live" and pv[0].label == "driver_phone"


def test_carro_entrando_pela_borda_nao_conta_como_frente():
    fake = Fake([DRIVER], [[150, 30, 160, 45]])
    chk = LivePhoneChecker(infer=fake, every_n=2, min_box_px=50)
    frame = np.zeros((720, 1280, 3), np.uint8)
    out = []
    for i in range(40):                              # traseira entrando por baixo: cresce, mas encosta na borda
        car = {"track_id": 3, "label": "car", "bbox": [0.3, 1.0 - (0.1 + 0.01 * i), 0.6, 1.0]}
        out += chk.update(frame, [car], i, i * 0.1)
    assert out == [] and fake.calls == 0
