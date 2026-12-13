"""Testes do processamento em lote (api/batch.py), conjuntos de teste (api/test_sets.py)
e do processamento de uma imagem com original/gabarito (api/upload.process_image_frame)."""

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

import api.batch as batch  # noqa: E402
import api.test_sets as ts  # noqa: E402
import api.upload as upload  # noqa: E402
from core.settings import settings  # noqa: E402
from infrastructure.storage.frame_storage import gt_label_path_for, original_path_for  # noqa: E402


def write_img(path: Path, value=120):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((60, 80, 3), value, np.uint8))
    return path


# ── process_image_frame ───────────────────────────────────────────────
class FakeCOCO:
    session = object()
    def detect(self, frame):
        return [{"label": "motorcycle", "category": "motorcycle", "confidence": 0.9, "bbox": [0.1, 0.1, 0.5, 0.9]}]


class FakeSession:
    added = []
    def add(self, o): FakeSession.added.append(o)
    def commit(self): pass
    def rollback(self): pass
    def close(self): pass


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    FakeSession.added = []
    monkeypatch.setattr(settings, "SAVE_FRAMES", True)
    monkeypatch.setattr(settings, "FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setattr(upload, "_get_coco_detector", lambda: FakeCOCO())
    monkeypatch.setattr(upload, "SessionLocal", FakeSession)
    monkeypatch.setattr(upload, "_still_phone", lambda f, d, n=3: ([], True))   # não carrega o ONNX real
    monkeypatch.setattr(upload, "analyze_image", lambda f, d: ([{
        "label": "BikesNoHelmets", "category": "helmet_violation", "confidence": 0.8,
        "bbox": [0.2, 0.1, 0.4, 0.4], "source_model": "helmet"}], {"helmet": True, "seatbelt": True}))
    return tmp_path


class TestProcessImageFrame:

    def test_so_especialistas_grava_capacete_e_guarda_original_e_gabarito(self, pipeline):
        gt = pipeline / "gt.txt"; gt.write_text("1 0.3 0.25 0.2 0.3\n")
        frame = np.full((60, 80, 3), 50, np.uint8)
        r = upload.process_image_frame(frame, "lote:x", only_specialists=True, gt_label_src=str(gt), with_preview=False)
        assert r["saved_count"] == 1 and [o.category for o in FakeSession.added] == ["helmet_violation"]
        fp = FakeSession.added[0].frame_path
        assert os.path.exists(fp) and os.path.exists(original_path_for(fp))
        assert Path(gt_label_path_for(fp)).read_text() == "1 0.3 0.25 0.2 0.3\n"
        assert cv2.imread(original_path_for(fp)).mean() == pytest.approx(50, abs=2)   # sem caixas desenhadas

    def test_sem_infracao_nao_salva_nada_no_modo_especialistas(self, pipeline, monkeypatch):
        monkeypatch.setattr(upload, "analyze_image", lambda f, d: ([], {"helmet": True, "seatbelt": True}))
        r = upload.process_image_frame(np.zeros((60, 80, 3), np.uint8), "lote:x", only_specialists=True, with_preview=False)
        assert r["saved_count"] == 0 and FakeSession.added == []
        assert not list((pipeline / "frames").rglob("*.jpg"))

    def test_modo_completo_grava_tudo(self, pipeline):
        r = upload.process_image_frame(np.zeros((60, 80, 3), np.uint8), "cam", full_pipeline=True)
        assert r["saved_count"] == 2 and "preview" in r


# ── lote ──────────────────────────────────────────────────────────────
class TestBatch:

    def test_lista_imagens_e_rotulos(self, tmp_path):
        a = write_img(tmp_path / "imgs" / "a.jpg"); write_img(tmp_path / "imgs" / "sub" / "b.png")
        (tmp_path / "imgs" / "notas.txt").write_text("x")
        assert [p.name for p in batch._list_images(tmp_path / "imgs")] == ["a.jpg", "b.png"]
        assert [p.name for p in batch._list_images(tmp_path / "imgs", recursive=False)] == ["a.jpg"]
        lst = tmp_path / "lista.txt"; lst.write_text("b.png\na.jpg\nfalta.jpg\n")
        assert [p.name for p in batch._list_images(tmp_path / "imgs", False, lst)] == ["a.jpg"]
        (tmp_path / "labels").mkdir(); (tmp_path / "labels" / "a.txt").write_text("0 .5 .5 .1 .1")
        assert batch._label_for(a, tmp_path / "labels").name == "a.txt"
        assert batch._label_for(a, None) is not None                                 # ../labels/a.txt

    def test_presets_com_aviso_de_vazamento(self, monkeypatch, tmp_path):
        monkeypatch.setattr(settings, "HELMET_DATASET_DIR", str(tmp_path / "h"))
        write_img(tmp_path / "h" / "images" / "valid" / "x.jpg")
        out = {p["key"]: p for p in batch.list_presets()["presets"]}
        assert out["capacete_validacao"]["disponivel"] and out["capacete_validacao"]["imagens"] == 1
        assert out["capacete_validacao"]["aviso"]
        assert not out["capacete_teste"]["disponivel"]

    def test_lote_de_pasta_processa_tudo(self, monkeypatch, tmp_path):
        for n in ("a.jpg", "b.jpg", "c.jpg"):
            write_img(tmp_path / "fotos" / n)
        (tmp_path / "fotos" / "a.txt").write_text("0 .5 .5 .2 .2")
        calls = []
        def fake(frame, cam, **kw):
            calls.append((cam, kw["gt_label_src"], kw["only_specialists"]))
            return {"saved_count": 1 if len(calls) != 2 else 0}
        monkeypatch.setattr(batch, "process_image_frame", fake)
        monkeypatch.setattr(batch.settings, "BATCH_ALLOWED_DIRS", str(tmp_path))   # fora do projeto
        r = batch.start_batch(batch.BatchRequest(folder=str(tmp_path / "fotos")))
        assert r["total"] == 3 and r["camera_id"] == "lote:fotos"
        for _ in range(100):
            if not batch.batch_status()["running"]:
                break
            time.sleep(0.02)
        st = batch.batch_status()
        assert (st["done"], st["with_detections"], st["saved_detections"], st["errors"]) == (3, 2, 2, 0)
        assert calls[0][1].endswith("a.txt") and calls[1][1] is None and calls[0][2] is True

    def test_erros_de_entrada(self, tmp_path):
        assert batch.start_batch(batch.BatchRequest(folder=str(tmp_path / "nao"))).status_code == 404
        assert batch.start_batch(batch.BatchRequest()).status_code == 422
        assert batch.start_batch(batch.BatchRequest(preset="xyz")).status_code == 404


# ── conjuntos de teste ────────────────────────────────────────────────
def det(tmp_path, **kw):
    fp = write_img(tmp_path / "frames" / "f1.jpg", 200)
    base = dict(id="d1", frame_path=str(fp), source_model="helmet-live", category="helmet_violation",
                label="BikesNoHelmets", bbox=[0.2, 0.2, 0.6, 0.8], is_correct=True, camera_id="video:x")
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def no_corrections(monkeypatch):
    monkeypatch.setattr(ts, "_correction", lambda i: {})


class TestTestSets:

    def test_slug(self):
        assert ts.slugify("Garupa sem Capacete / Noite!") == "garupa_sem_capacete_noite"

    def test_validada_correta_vira_rotulo_e_usa_original(self, tmp_path, no_corrections):
        d = det(tmp_path)
        write_img(Path(original_path_for(d.frame_path)), 30)
        r = ts.save_to_test_set(d, "Noite", tmp_path / "sets")
        out = tmp_path / "sets" / "noite" / "helmet"
        assert r["com_anotacoes"] is False and r["label_source"] == "validação"
        assert (out / "labels" / "f1.txt").read_text() == "1 0.400000 0.500000 0.400000 0.600000\n"
        assert cv2.imread(str(out / "images" / "f1.jpg")).mean() == pytest.approx(30, abs=2)
        assert "1: BikesNoHelmets" in (out / "data.yaml").read_text()

    def test_gabarito_do_dataset_tem_prioridade(self, tmp_path, no_corrections):
        d = det(tmp_path, is_correct=None)
        Path(gt_label_path_for(d.frame_path)).write_text("0 0.5 0.5 0.3 0.3\n")
        r = ts.save_to_test_set(d, "dataset", tmp_path / "sets")
        assert r["label_source"] == "gabarito do dataset"

    def test_pendente_ou_incorreta_sem_correcao_sao_recusadas(self, tmp_path, no_corrections):
        with pytest.raises(ValueError, match="pendente"):
            ts.save_to_test_set(det(tmp_path, is_correct=None), "c", tmp_path / "sets")
        with pytest.raises(ValueError, match="incorreta"):
            ts.save_to_test_set(det(tmp_path, is_correct=False), "c", tmp_path / "sets")
        assert not list((tmp_path / "sets").rglob("*.jpg"))

    def test_incorreta_com_correcao_usa_a_correcao(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ts, "_correction", lambda i: {"corrected_label": "BikesHelmets", "corrected_bbox": [0, 0, 0.5, 0.5]})
        ts.save_to_test_set(det(tmp_path, is_correct=False), "c", tmp_path / "sets")
        assert (tmp_path / "sets" / "c" / "helmet" / "labels" / "f1.txt").read_text().startswith("0 0.250000")

    def test_varias_deteccoes_da_mesma_imagem_acumulam(self, tmp_path, no_corrections):
        ts.save_to_test_set(det(tmp_path), "c", tmp_path / "sets")
        ts.save_to_test_set(det(tmp_path, id="d2", bbox=[0.1, 0.1, 0.2, 0.2]), "c", tmp_path / "sets")
        ts.save_to_test_set(det(tmp_path), "c", tmp_path / "sets")                    # repetida: não duplica
        assert len((tmp_path / "sets" / "c" / "helmet" / "labels" / "f1.txt").read_text().splitlines()) == 2

    def test_cinto_e_veiculo_vao_para_pastas_proprias(self, tmp_path, no_corrections):
        ts.save_to_test_set(det(tmp_path, source_model="seatbelt", category="seatbelt_violation",
                                label="person_without_seatbelt"), "c", tmp_path / "sets")
        ts.save_to_test_set(det(tmp_path, id="d3", source_model="radar-virtual", category="vehicle", label="car"),
                            "c", tmp_path / "sets")
        assert {p.name for p in (tmp_path / "sets" / "c").iterdir()} == {"seatbelt", "coco"}
