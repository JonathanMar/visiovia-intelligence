"""Testes dos modelos extras (infrastructure/detectors/plugins.py, docs/NOVOS_MODELOS.md)."""

import json
import logging
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from infrastructure.detectors import plugins as P  # noqa: E402
from infrastructure.detectors.specialists import (  # noqa: E402
    HELMET_CLASSES, SEATBELT_CLASSES, SpecialistModel, analyze_image,
)
from workers.seatbelt_worker import postprocess_seatbelt  # noqa: E402

FRAME = np.zeros((400, 800, 3), np.uint8)


class FakeSession:
    def __init__(self, channels):
        self.channels = channels

    def get_outputs(self):
        return [type("O", (), {"shape": [1, self.channels, 8400]})()]


class FakeYOLO:
    """YOLO de nc classes: uma caixa no centro de cada recorte, da classe pedida."""

    def __init__(self, nc, cls, conf=0.9, channels=None):
        self.nc, self.cls, self.conf, self.crops = nc, cls, conf, []
        self.session = FakeSession(channels if channels is not None else 4 + nc)

    def predict_with_metadata(self, crop):
        self.crops.append(crop.shape[:2])
        h, w = crop.shape[:2]
        out = np.zeros((1, 4 + self.nc, 10), np.float32)
        out[0, :4, 0] = [320, 320, 128, 128]
        out[0, 4 + self.cls, 0] = self.conf
        return [out], {"pad_x": 0, "pad_y": 0, "scale_x": 640 / w, "scale_y": 640 / h, "orig_w": w, "orig_h": h}


SIGNS = [
    {"label": "R-1", "category": "traffic_sign_stop", "display": "Placa PARE"},
    {"label": "R-6a", "category": "traffic_sign_no_parking", "display": "Proibido estacionar"},
    {"label": "R-3", "category": "no_entry_violation", "display": "Entrou na contramão (placa)"},
]


def write_cfg(tmp_path, models, onnx_files=("placas.onnx",)):
    for f in onnx_files:
        (tmp_path / f).write_bytes(b"onnx")
    cfg = tmp_path / "plugins.json"
    cfg.write_text(json.dumps({"models": models}), encoding="utf-8")
    return str(cfg)


def sign_spec(**kw):
    spec = {"name": "placas", "title": "Placas de trânsito", "file": "placas.onnx", "classes": SIGNS}
    spec.update(kw)
    return spec


def factory(cls=0, channels=None, made=None):
    def make(spec, path):
        fake = FakeYOLO(len(spec.classes), cls, channels=channels)
        if made is not None:
            made.append((spec.name, path, fake))
        return fake
    return make


@pytest.fixture(autouse=True)
def _no_cache():
    P.reset_plugins_cache()
    yield
    P.reset_plugins_cache()


class TestDecoder:

    def test_n_classes_com_nomes(self):
        out = np.zeros((1, 7, 4), np.float32)
        out[0, :4, 0] = [320, 320, 64, 64]
        out[0, 4 + 2, 0] = 0.8
        (d,) = postprocess_seatbelt([out], 0.4, 640, 640, None, class_names={0: "a", 1: "b", 2: "c"})
        assert d["label"] == "c" and d["class_id"] == 2
        assert d["bbox"] == pytest.approx([0.45, 0.45, 0.55, 0.55])

    def test_numero_de_classes_errado_falha_com_mensagem_clara(self):
        out = np.zeros((1, 9, 4), np.float32)
        with pytest.raises(ValueError, match="esperado"):
            postprocess_seatbelt([out], 0.4, class_names={0: "a", 1: "b"})

    def test_cinto_continua_igual_sem_class_names(self):
        out = np.zeros((1, 6, 4), np.float32)
        out[0, :4, 0] = [320, 320, 64, 64]
        out[0, 4, 0] = 0.9
        (d,) = postprocess_seatbelt([out], 0.4)
        assert d["label"] == "person_without_seatbelt" and d["category"] == "seatbelt_violation"


class TestConfig:

    def test_sem_arquivo_nenhum_extra(self, tmp_path):
        assert P.load_plugins(str(tmp_path / "nao-existe.json")) == []

    def test_carrega_e_descreve_sem_vazar_caminho(self, tmp_path):
        (p,) = P.load_plugins(write_cfg(tmp_path, [sign_spec()]), detector_factory=factory())
        assert p.enabled and p.error is None and p.source == "plugin:placas"
        d = p.describe()
        assert d["file"] == "placas.onnx" and str(tmp_path) not in json.dumps(d)
        assert [c["violation"] for c in d["classes"]] == [False, False, True]

    def test_caminho_relativo_ao_json(self, tmp_path):
        made = []
        P.load_plugins(write_cfg(tmp_path, [sign_spec()]), detector_factory=factory(made=made))
        assert made[0][1] == str(tmp_path / "placas.onnx")

    @pytest.mark.parametrize("bad", [
        sign_spec(name="Placas"),                                         # maiúscula
        sign_spec(name="helmet"),                                         # nome do sistema
        sign_spec(classes=[{"label": "x", "category": "helmet_violation"}]),   # categoria do sistema
        sign_spec(classes=[{"label": "x", "category": "Com Espaço"}]),
        sign_spec(classes=[]),
        sign_spec(conf=1.5),
        sign_spec(input_size=650),                                        # não é múltiplo de 32
        sign_spec(regions=["ceu"]),
        sign_spec(classes=[{"label": "x", "category": "a_b"}, {"label": "x", "category": "c_d"}]),  # classe repetida
    ])
    def test_json_invalido_desliga_todos_e_avisa(self, tmp_path, caplog, bad):
        with caplog.at_level(logging.ERROR):
            assert P.load_plugins(write_cfg(tmp_path, [bad]), detector_factory=factory()) == []
        assert "inválido" in caplog.text

    def test_json_malformado(self, tmp_path):
        cfg = tmp_path / "plugins.json"
        cfg.write_text("{ nao e json", encoding="utf-8")
        assert P.load_plugins(str(cfg)) == []

    def test_nomes_e_categorias_repetidos_entre_modelos(self, tmp_path):
        two = [sign_spec(), sign_spec(name="placas2")]
        assert P.load_plugins(write_cfg(tmp_path, two), detector_factory=factory()) == []

    def test_arquivo_ausente_fica_desativado_com_motivo(self, tmp_path):
        (p,) = P.load_plugins(write_cfg(tmp_path, [sign_spec(file="outro.onnx")]), detector_factory=factory())
        assert not p.enabled and "não encontrado" in p.error

    def test_enabled_false(self, tmp_path):
        (p,) = P.load_plugins(write_cfg(tmp_path, [sign_spec(enabled=False)]), detector_factory=factory())
        assert not p.enabled and "enabled=false" in p.error

    def test_saida_do_onnx_com_outro_numero_de_classes(self, tmp_path):
        (p,) = P.load_plugins(write_cfg(tmp_path, [sign_spec()]), detector_factory=factory(channels=4 + 43))
        assert not p.enabled and "43 classes" in p.error


class TestRun:

    def load(self, tmp_path, cls=0, made=None, **kw):
        return P.load_plugins(write_cfg(tmp_path, [sign_spec(**kw)]), detector_factory=factory(cls, made=made))

    def test_imagem_inteira(self, tmp_path):
        dets, status = P.run_plugins(FRAME, [], self.load(tmp_path))
        (d,) = dets
        assert status == {"placas": True}
        assert d["source_model"] == "plugin:placas" and d["category"] == "traffic_sign_stop"
        assert d["label"] == "R-1" and d["display"] == "Placa PARE"

    def test_recortes_dos_veiculos(self, tmp_path):
        made = []
        plugins = self.load(tmp_path, cls=2, made=made, regions=["vehicles"])
        car = {"label": "car", "bbox": [0.1, 0.1, 0.5, 0.9]}
        moto = {"label": "motorcycle", "bbox": [0.6, 0.2, 0.8, 0.9]}
        dets, _ = P.run_plugins(FRAME, [car, moto], plugins)
        assert len(made[0][2].crops) == 1                       # só o carro; a imagem inteira não
        assert dets[0]["category"] == "no_entry_violation"
        assert 0.1 <= dets[0]["bbox"][0] and dets[0]["bbox"][2] <= 0.6

    def test_sem_regiao_nao_roda(self, tmp_path):
        made = []
        dets, _ = P.run_plugins(FRAME, [], self.load(tmp_path, made=made, regions=["motorcycles"]))
        assert dets == [] and made[0][2].crops == []

    def test_video_false_pula_nos_videos(self, tmp_path):
        plugins = self.load(tmp_path, video=False)
        assert P.run_plugins(FRAME, [], plugins, video=True)[0] == []
        assert len(P.run_plugins(FRAME, [], plugins, video=False)[0]) == 1

    def test_extra_com_defeito_nao_derruba(self, tmp_path):
        plugins = self.load(tmp_path)

        def boom(_crop):
            raise RuntimeError("falhou")
        plugins[0].model.detector.predict_with_metadata = boom
        assert P.run_plugins(FRAME, [], plugins) == ([], {"placas": True})

    def test_analyze_image_junta_os_extras(self, tmp_path):
        from test_specialists import FakeONNX
        helmet = SpecialistModel("helmet", "/f", HELMET_CLASSES, 0.4, detector=FakeONNX(1))
        seatbelt = SpecialistModel("seatbelt", "/f", SEATBELT_CLASSES, 0.4, detector=None)
        dets, models = analyze_image(FRAME, [], helmet, seatbelt, plugins=self.load(tmp_path))
        assert models == {"helmet": True, "seatbelt": False, "placas": True}
        assert {d["source_model"] for d in dets} == {"helmet", "plugin:placas"}

    def test_analyze_image_sem_extras_igual_a_antes(self):
        from test_specialists import FakeONNX
        helmet = SpecialistModel("helmet", "/f", HELMET_CLASSES, 0.4, detector=FakeONNX(1))
        seatbelt = SpecialistModel("seatbelt", "/f", SEATBELT_CLASSES, 0.4, detector=None)
        dets, models = analyze_image(FRAME, [], helmet, seatbelt, plugins=[])
        assert models == {"helmet": True, "seatbelt": False}
        assert all(d["source_model"] == "helmet" for d in dets)


class TestIntegracao:

    def test_upload_trata_extra_como_especialista(self):
        from api.upload import _ascii, _is_specialist
        assert _is_specialist("plugin:placas") and _is_specialist("helmet")
        assert not _is_specialist("coco") and not _is_specialist(None)
        assert _ascii("Placa de contramão à frente") == "Placa de contramao a frente"

    def test_metricas_por_modelo(self, tmp_path, monkeypatch):
        from api import model_metrics as M
        plugins = P.load_plugins(write_cfg(tmp_path, [sign_spec()]), detector_factory=factory())
        monkeypatch.setattr(M, "get_plugins", lambda: plugins)
        assert M.model_of("plugin:placas", "no_entry_violation", "R-3") == "plugin:placas"
        rows = [("plugin:placas", "no_entry_violation", "R-3", True, 3),
                ("plugin:antigo", "x_violation", "x", False, 1)]
        out = {m["model"]: m for m in M.summarize_validations(rows)}
        assert out["plugin:placas"]["name"] == "Placas de trânsito (modelo extra)"
        assert out["plugin:placas"]["correct"] == 3
        assert out["plugin:placas"]["by_category"][0]["name"] == "Entrou na contramão (placa)"
        assert "fora do plugins.json" in out["plugin:antigo"]["name"]

    def test_api_models_lista_sem_caminhos(self, tmp_path, monkeypatch):
        from api import model_metrics as M
        plugins = P.load_plugins(write_cfg(tmp_path, [sign_spec()]), detector_factory=factory())
        monkeypatch.setattr(M, "get_plugins", lambda: plugins)
        out = M.list_models()
        assert {b["name"] for b in out["builtin"]} == {"coco", "helmet", "seatbelt", "phone"}
        assert out["plugins"][0]["name"] == "placas"
        assert "/" not in json.dumps([b["file"] for b in out["builtin"]] + [out["plugins_file"]])

    def test_exemplo_versionado_e_valido(self):
        here = os.path.dirname(__file__)
        example = os.path.join(here, "../../../models_local/plugins.example.json")
        with open(example, encoding="utf-8") as f:
            P.PluginsFile.model_validate(json.load(f))


def test_plugin_regions_teto_de_recortes():
    from infrastructure.detectors.plugins import MAX_REGIONS, PluginSpec, plugin_regions
    spec = PluginSpec(name="placas", title="Placas", file="x.onnx", regions=["persons"],
                      classes=[{"label": "a", "category": "traffic_sign_a", "display": "A"}])
    dets = [{"label": "person", "bbox": [0.0, 0.0, 0.1 + i * 0.01, 0.5]} for i in range(MAX_REGIONS + 8)]
    full, regions = plugin_regions(spec, dets, 1000, 1000)
    assert not full and len(regions) == MAX_REGIONS
    assert regions[0][2] == max(d["bbox"][2] for d in dets)   # os maiores ficam


def test_upload_dir_aceita_variavel_de_ambiente(monkeypatch, tmp_path):
    import importlib
    import api.stats as stats
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "up"))
    try:
        importlib.reload(stats)
        assert stats.UPLOAD_DIR == str(tmp_path / "up") and (tmp_path / "up").is_dir()
    finally:
        monkeypatch.delenv("UPLOAD_DIR")
        importlib.reload(stats)
