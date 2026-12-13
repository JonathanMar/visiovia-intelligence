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


# ── vídeo enviado (infrastructure/detectors/phone_video.py) ─────────────────
from infrastructure.detectors.phone_video import VideoPhoneChecker, VideoPhoneParams, driver_zone  # noqa: E402

CAR = {"label": "car", "category": "vehicle", "bbox": [0.20, 0.20, 0.80, 0.90]}   # carro grande, de frente


def _fake(results):
    """Modelo falso: devolve a próxima lista de [(caixa em px do recorte, conf)] a cada chamada."""
    calls = []

    def infer(crop):
        calls.append(crop.shape)
        return results.pop(0) if results else []
    return infer, calls


def _frame():
    return np.zeros((2160, 3840, 3), np.uint8)       # 4K: o recorte sai do quadro original


def test_video_celular_um_quadro_forte_confirma_uma_vez_por_carro():
    infer, calls = _fake([[([100, 100, 140, 160], 0.55)]])
    ck = VideoPhoneChecker(infer, VideoPhoneParams(check_dt=0))
    ck.set_cars([CAR], 0.0)
    assert ck.hot(0.1)
    out = ck.check(_frame(), 0.1)
    assert len(out) == 1 and out[0]["category"] == "phone_violation" and out[0]["confidence"] == 0.55
    assert out[0]["bbox"] == [round(v, 4) for v in driver_zone(CAR["bbox"], ck.p)]
    assert calls[0][1] > 1000                         # recorte do 4K, não do quadro reduzido a 1920
    # o mesmo carro não gera outra suspeita, e sai da lista de verificação
    ck.set_cars([CAR], 0.2)
    assert ck.check(_frame(), 0.3) == [] and not ck.hot(0.3)


def test_video_celular_dois_fracos_confirmam_um_fraco_nao():
    infer, _ = _fake([[([100, 100, 140, 160], 0.30)], [], [([110, 100, 150, 160], 0.28)]])
    ck = VideoPhoneChecker(infer, VideoPhoneParams(check_dt=0))
    ck.set_cars([CAR], 0.0)
    assert ck.check(_frame(), 0.05) == []
    assert ck.check(_frame(), 0.10) == []
    assert len(ck.check(_frame(), 0.15)) == 1


def test_video_celular_ignora_painel_sinal_fraco_e_carro_pequeno():
    p = VideoPhoneParams(check_dt=0)
    z = driver_zone(CAR["bbox"], p)
    h = int((z[3] - z[1]) * 2160)
    infer, _ = _fake([[([100, h - 20, 140, h - 2], 0.9)], [([100, 100, 140, 160], 0.12)]] * 3)
    ck = VideoPhoneChecker(infer, p)
    ck.set_cars([CAR], 0.0)
    assert ck.check(_frame(), 0.05) == []            # suporte no painel (faixa de baixo)
    assert ck.check(_frame(), 0.10) == []            # 0,12: abaixo do limite fraco
    small = {"label": "car", "bbox": [0.4, 0.4, 0.5, 0.5]}
    ck2 = VideoPhoneChecker(infer, p)
    ck2.set_cars([small, {"label": "truck", "bbox": CAR["bbox"]}], 0.0)
    assert not ck2.hot(0.1)                          # carro pequeno e caminhão não são verificados


def test_video_celular_carro_some_e_sem_modelo_fica_desligado():
    infer, _ = _fake([])
    ck = VideoPhoneChecker(infer)
    ck.set_cars([CAR], 0.0)
    assert ck.hot(0.5) and not ck.hot(0.7)           # sem ser visto há mais de keep_s
    off = VideoPhoneChecker(None)
    off.set_cars([CAR], 0.0)
    assert not off.enabled and off.check(_frame(), 0.1) == []


def test_video_celular_falha_do_modelo_desliga_sem_derrubar():
    def boom(crop):
        raise RuntimeError("gpu")
    ck = VideoPhoneChecker(boom, VideoPhoneParams(check_dt=0))
    ck.set_cars([CAR], 0.0)
    assert ck.check(_frame(), 0.1) == [] and not ck.enabled


def test_video_celular_modelo_ausente_devolve_none(tmp_path):
    from infrastructure.detectors.phone_video import yolo_phone_infer
    assert yolo_phone_infer(str(tmp_path / "nao_existe.onnx")) is None


def test_video_celular_caixas_duplicadas_do_mesmo_carro_dao_uma_suspeita():
    infer, _ = _fake([[([100, 100, 140, 160], 0.55)], [([100, 100, 140, 160], 0.55)]])
    ck = VideoPhoneChecker(infer, VideoPhoneParams(check_dt=0))
    parcial = {"label": "car", "bbox": [0.45, 0.18, 0.85, 0.80]}   # o detector deu 2 caixas pro mesmo carro
    ck.set_cars([CAR], 0.0)
    from infrastructure.detectors.phone_video import _Car
    ck.cars.append(_Car(list(parcial["bbox"]), 0.0))
    assert len(ck.check(_frame(), 0.1)) == 1 and not ck.hot(0.1)


def test_video_celular_varias_caixas_no_mesmo_quadro_contam_um_acerto():
    infer, _ = _fake([[([100, 100, 140, 160], 0.30), ([102, 101, 141, 161], 0.29), ([99, 99, 139, 159], 0.27)]])
    ck = VideoPhoneChecker(infer, VideoPhoneParams(check_dt=0))
    ck.set_cars([CAR], 0.0)
    assert ck.check(_frame(), 0.1) == [] and len(ck.cars[0].hit_ts) == 1


def test_video_celular_carro_que_chega_nao_assume_o_estacionado_ao_lado():
    ck = VideoPhoneChecker(lambda crop: [], VideoPhoneParams(check_dt=0))
    parado, chegando = [0.0, 0.30, 0.24, 0.65], [0.24, 0.31, 0.56, 0.76]
    ck.set_cars([{"label": "car", "bbox": parado}, {"label": "car", "bbox": chegando}], 0.0)
    # o carro que chega cresce e encosta no estacionado (predio_info_01)
    ck.set_cars([{"label": "car", "bbox": [0.03, 0.33, 0.53, 0.99]}, {"label": "car", "bbox": parado}], 0.1)
    boxes = sorted(c.bbox for c in ck.cars)
    assert boxes == [parado, [0.03, 0.33, 0.53, 0.99]]


def test_video_celular_dois_fracos_distantes_no_tempo_nao_confirmam():
    weak = [([100, 100, 140, 160], 0.26)]
    infer, _ = _fake([weak, weak])
    ck = VideoPhoneChecker(infer, VideoPhoneParams(check_dt=0))
    ck.set_cars([CAR], 0.0)
    assert ck.check(_frame(), 0.1) == []
    ck.set_cars([CAR], 1.5)
    assert ck.check(_frame(), 1.6) == []              # 1,5 s depois: fora da janela de 1 s


def test_video_celular_custo_limitado():
    infer, calls = _fake([])
    ck = VideoPhoneChecker(infer, VideoPhoneParams(check_dt=0, max_crops=2, car_budget_s=5.0, max_infer=5, keep_s=5.0))
    many = [{"label": "car", "bbox": [0.02 + 0.03 * k, 0.2, 0.5 + 0.03 * k, 0.9]} for k in range(4)]
    from infrastructure.detectors.phone_video import _Car
    ck.cars = [_Car(list(d["bbox"]), 0.0) for d in many]   # 4 carros grandes distintos
    ck.check(_frame(), 0.0)
    assert len(calls) == 2                            # só os 2 maiores por verificação
    ck.check(_frame(), 0.5); ck.check(_frame(), 0.9)
    assert len(calls) == 5                            # teto de inferências do vídeo
    ck2 = VideoPhoneChecker(infer, VideoPhoneParams(check_dt=0, car_budget_s=1.0))
    ck2.set_cars([CAR], 0.0)
    for t in (0.0, 0.5, 1.0):
        ck2.set_cars([CAR], t); ck2.check(_frame(), t)
    ck2.set_cars([CAR], 1.2); ck2.check(_frame(), 1.2)
    assert not ck2.hot(1.3)                           # 1 s sem sinal: desiste do carro parado


def test_video_celular_intervalo_entre_verificacoes_em_tempo():
    infer, calls = _fake([])
    ck = VideoPhoneChecker(infer)                     # check_dt = 1/30 s
    ck.set_cars([CAR], 0.0)
    for k in range(12):                               # 60 qps durante 0,2 s
        ck.check(_frame(), k / 60)
    assert len(calls) == 6


def test_video_celular_modelo_letterbox_e_escala(monkeypatch, tmp_path):
    import infrastructure.detectors.ort_providers as ort_providers
    from infrastructure.detectors import phone_video

    class Inp:
        name, shape = "images", [1, 3, 1280, 1280]

    class Sess:
        def get_inputs(self):
            return [Inp()]

        def run(self, _, feed):
            assert feed["images"].shape == (1, 3, 1280, 1280)
            out = np.zeros((1, 84, 3), np.float32)
            out[0, :4, 0] = [640, 320, 128, 64]       # caixa em pixels da entrada 1280
            out[0, 4 + 67, 0] = 0.6
            out[0, 4 + 67, 1] = 0.05                  # abaixo do limite
            return [out]
    f = tmp_path / "m.onnx"; f.write_bytes(b"x")
    monkeypatch.setattr(ort_providers, "create_session", lambda path: Sess())
    infer = phone_video.yolo_phone_infer(str(f))
    res = infer(np.zeros((400, 800, 3), np.uint8))   # recorte não quadrado: escala 1280/800 = 1,6
    assert len(res) == 1 and abs(res[0][1] - 0.6) < 1e-6
    assert [round(v) for v in res[0][0]] == [360, 180, 440, 220]
    phone_video._infer_cache.pop(str(f), None)


def test_video_celular_modelo_copiado_depois_passa_a_valer(tmp_path):
    from infrastructure.detectors import phone_video
    f = tmp_path / "depois.onnx"
    assert phone_video.yolo_phone_infer(str(f)) is None
    assert str(f) not in phone_video._infer_cache       # falha não fica em cache


def test_video_celular_keep_s_acompanha_o_frame_skip():
    import api.upload as upload_api
    upload_api.settings.VIDEO_PHONE = False
    try:
        assert upload_api._video_phone_checker(2.0).p.keep_s == 2.0
    finally:
        upload_api.settings.VIDEO_PHONE = True


# ── foto: um quadro só ──────────────────────────────────────────────────────
from infrastructure.detectors.phone_video import check_still  # noqa: E402


def _foto():
    return np.zeros((1080, 1920, 3), np.uint8)       # imagem já reduzida pelo envio


def test_foto_celular_so_acerto_forte_vale():
    infer, _ = _fake([[([100, 100, 140, 160], 0.55)]])
    out = check_still(_foto(), [CAR], infer)
    assert len(out) == 1 and out[0]["category"] == "phone_violation" and out[0]["source_model"] == "phone_still"
    assert "phone_bbox" in out[0]
    infer, _ = _fake([[([100, 100, 140, 160], 0.30)]])   # fraco: na foto não há como confirmar no tempo
    assert check_still(_foto(), [CAR], infer) == []


def test_foto_celular_ignora_painel_carro_pequeno_e_sem_modelo():
    z = driver_zone(CAR["bbox"], VideoPhoneParams())
    zh = (z[3] - z[1]) * 1080
    infer, _ = _fake([[([100, zh - 5, 140, zh], 0.9)]])   # no painel (suporte)
    assert check_still(_foto(), [CAR], infer) == []
    pequeno = {"label": "car", "bbox": [0.4, 0.4, 0.5, 0.5]}
    infer, calls = _fake([[([1, 1, 5, 5], 0.9)]])
    assert check_still(_foto(), [pequeno], infer) == [] and calls == []
    assert check_still(_foto(), [CAR], None) == []


def test_foto_celular_caixa_duplicada_e_falha_do_modelo():
    infer, _ = _fake([[([100, 100, 140, 160], 0.6)], [([100, 100, 140, 160], 0.6)]])
    dup = {"label": "car", "bbox": [0.21, 0.2, 0.8, 0.9]}
    assert len(check_still(_foto(), [CAR, dup], infer)) == 1

    def quebra(crop):
        raise RuntimeError("onnx")
    assert check_still(_foto(), [CAR], quebra) == []


def test_imagem_enviada_e_teste_mostram_celular(monkeypatch):
    import api.upload as up
    monkeypatch.setattr(up.settings, "VIDEO_PHONE", True)
    monkeypatch.setattr("infrastructure.detectors.phone_video.yolo_phone_infer",
                        lambda p: (lambda crop: [([100, 100, 140, 160], 0.7)]))
    dets, on = up._still_phone(_foto(), [CAR])
    assert on and dets and dets[0]["source_model"] in up.SPECIALIST_SOURCES
    monkeypatch.setattr(up.settings, "VIDEO_PHONE", False)
    assert up._still_phone(_foto(), [CAR]) == ([], False)
    html = open(os.path.join(os.path.dirname(__file__), "..", "..", "services", "inference-service",
                             "static", "teste.html"), encoding="utf-8").read()
    assert "phone_violation: 'celular ao volante'" in html and "'celular ao volante'])" in html


def test_lote_nao_roda_celular_e_conjunto_de_teste_recusa_celular(tmp_path):
    import inspect
    from types import SimpleNamespace
    import api.batch as batch
    from api.test_sets import save_to_test_set
    assert "phone=False" in inspect.getsource(batch)          # datasets de capacete/cinto: celular fica de fora
    img = tmp_path / "f.jpg"; img.write_bytes(b"x")
    det = SimpleNamespace(frame_path=str(img), source_model="phone_still", category="phone_violation", label="phone_in_hand")
    import pytest
    with pytest.raises(ValueError, match="Ainda não há conjunto de teste"):
        save_to_test_set(det, "noite", tmp_path / "sets")
    assert not (tmp_path / "sets").exists() or not any((tmp_path / "sets").rglob("*.jpg"))


def test_foto_celular_caixa_duplicada_sem_celular_nao_repete_inferencia():
    infer, calls = _fake([[], []])
    dup = {"label": "car", "bbox": [0.21, 0.2, 0.8, 0.9]}
    assert check_still(_foto(), [CAR, dup], infer) == [] and len(calls) == 1


def test_visitante_verifica_no_maximo_dois_carros():
    import inspect
    from api import demo
    assert "phone_max_cars=2" in inspect.getsource(demo._detect)
