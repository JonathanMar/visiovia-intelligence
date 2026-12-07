"""Testes de domain/evaluation.py e api/reporting.py (protocolo de avaliação do TCC)."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../services/inference-service"))
os.environ.setdefault("RTSP_URL", "rtsp://test:test@localhost/stream")

from domain.evaluation import (  # noqa: E402
    BACKGROUND, actual_class, confusion_matrix, count_errors, describe, per_class_metrics,
    precision_recall_f1, to_units, wilson_interval,
)


class TestWilson:

    def test_valores_de_referencia(self):
        lo, hi = wilson_interval(8, 10)
        assert round(lo, 3) == 0.490 and round(hi, 3) == 0.943
        lo, hi = wilson_interval(24, 27)                       # capacete no campus (monografia)
        assert round(100 * lo, 1) == 71.9 and round(100 * hi, 1) == 96.1

    def test_extremos_e_entrada_invalida(self):
        assert wilson_interval(0, 0) == (None, None)
        lo, hi = wilson_interval(0, 5)
        assert lo == 0.0 and round(100 * hi, 1) == 43.4
        with pytest.raises(ValueError):
            wilson_interval(6, 5)

    def test_painel_por_modelo_usa_a_mesma_formula(self):
        from api.model_metrics import wilson_interval as painel
        lo, hi = wilson_interval(389, 397, z=1.96)
        assert painel(389, 397) == (round(100 * lo, 1), round(100 * hi, 1))


class TestPrecisionRecallF1:

    def test_com_fn(self):
        m = precision_recall_f1(tp=8, fp=2, fn=2)
        assert m["precision"] == 0.8 and m["recall"] == 0.8
        assert m["f1"] == pytest.approx(0.8)

    def test_sem_fn_revocacao_indefinida(self):
        m = precision_recall_f1(tp=24, fp=3)
        assert m["precision"] == pytest.approx(24 / 27)
        assert m["recall"] is None and m["f1"] is None and m["recall_ci95"] == [None, None]

    def test_sem_amostra(self):
        m = precision_recall_f1(0, 0, 0)
        assert m["precision"] is None and m["recall"] is None and m["f1"] is None


class TestClasseReal:

    @pytest.mark.parametrize("pred, final, ok, esperado", [
        ("helmet_violation", "helmet_violation", True, "helmet_violation"),
        ("helmet_violation", "helmet_violation", False, BACKGROUND),   # não havia moto sem capacete
        ("helmet_violation", "helmet_ok", False, "helmet_ok"),         # era moto COM capacete
        ("vehicle", "vehicle", None, None),                            # pendente
    ])
    def test_casos(self, pred, final, ok, esperado):
        assert actual_class(pred, final, ok) == esperado


class TestMatrizConfusao:

    def test_linhas_predito_colunas_real(self):
        pairs = [("helmet_violation", "helmet_violation")] * 5 + [("helmet_violation", BACKGROUND)] * 2 \
            + [("helmet_violation", "helmet_ok")] + [("helmet_ok", "helmet_ok")] * 3
        cm = confusion_matrix(pairs, ["helmet_violation", "helmet_ok"])
        assert cm["rows_predicted"] == ["helmet_violation", "helmet_ok"]
        assert cm["cols_actual"] == ["helmet_violation", "helmet_ok", BACKGROUND]
        assert cm["matrix"] == [[5, 1, 2], [0, 3, 0]]
        assert cm["n"] == 11

    def test_classe_fora_da_lista_entra_ao_fim(self):
        cm = confusion_matrix([("vehicle", "person")], ["vehicle"])
        assert cm["cols_actual"] == ["vehicle", "person"] and cm["matrix"] == [[0, 1]]


def _rec(i, tid, ok, pred="vehicle", final=None, cam="video:A"):
    return {"id": f"r{i}", "camera_id": cam, "track_id": tid, "pred": pred, "final": final or pred, "is_correct": ok}


class TestUnidadeDeAnalise:

    def test_evento_agrupa_registros_do_mesmo_track(self):
        recs = [_rec(1, "7", True), _rec(2, "7", True), _rec(3, "7", False),   # 2 de 3 corretos → correto
                _rec(4, "8", False), _rec(5, "8", True),                       # empate → incorreto
                _rec(6, None, True),                                           # sem track: unidade própria
                _rec(7, "9", None)]                                            # pendente: ignorado
        ev = to_units(recs, by="event")
        assert len(ev) == 3
        by_key = {tuple(u["key"]): u for u in ev}
        assert by_key[("video:A", "7", "vehicle")]["correct"] is True
        assert by_key[("video:A", "8", "vehicle")]["correct"] is False
        assert by_key[("video:A", "8", "vehicle")]["actual"] == BACKGROUND
        assert len(to_units(recs, by="detection")) == 6

    def test_mesmo_track_em_cameras_diferentes_nao_se_mistura(self):
        recs = [_rec(1, "1", True, cam="A"), _rec(2, "1", False, cam="B")]
        assert len(to_units(recs, by="event")) == 2

    def test_unidade_invalida(self):
        with pytest.raises(ValueError):
            to_units([], by="frame")

    def test_metricas_por_classe_com_gabarito(self):
        recs = [_rec(i, str(i), i < 8, pred="helmet_violation") for i in range(10)]   # 8 TP, 2 FP
        m = per_class_metrics(to_units(recs), gt_positives={"helmet_violation": 10})
        c = m["helmet_violation"]
        assert (c["n"], c["tp"], c["fp"], c["fn"]) == (10, 8, 2, 2)
        assert c["precision"] == 0.8 and c["recall"] == 0.8 and c["f1"] == pytest.approx(0.8)

    def test_classe_corrigida_conta_como_fp_da_predita(self):
        recs = [_rec(1, "1", False, pred="helmet_violation", final="helmet_ok")]
        m = per_class_metrics(to_units(recs))
        assert m["helmet_violation"]["fp"] == 1 and m["helmet_violation"]["tp"] == 0


class TestContagem:

    def test_mae_e_acerto_global(self):
        r = count_errors([("C001", 8, 10), ("C002", 2, 2), ("C003", 5, None), ("C004", None, 3)])
        assert r["n"] == 2
        assert r["mae"] == 1.0
        assert r["global_accuracy"] == pytest.approx(1 - 2 / 12)
        assert r["items"][0]["error"] == -2

    def test_sem_pares(self):
        r = count_errors([])
        assert r["n"] == 0 and r["mae"] is None and r["global_accuracy"] is None


class TestDescricao:

    def test_percentil_95(self):
        d = describe(range(1, 101))
        assert d["n"] == 100 and d["mean"] == 50.5 and d["min"] == 1 and d["max"] == 100
        assert d["p95"] == pytest.approx(95.05)

    def test_vazio(self):
        assert describe([]) == {"n": 0, "mean": None, "min": None, "max": None, "p95": None}


# ── api/reporting.py ────────────────────────────────────────────────────────

@pytest.fixture
def report_env(tmp_path, monkeypatch):
    """Banco SQLite temporário + caminhos de gabarito/ablação temporários."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from core.settings import settings
    from infrastructure.database.database import Base
    from infrastructure.database.models import DetectionModel

    engine = create_engine(f"sqlite:///{tmp_path/'t.db'}")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    monkeypatch.setattr(settings, "GROUND_TRUTH_PATH", str(tmp_path / "gt.json"))
    monkeypatch.setattr(settings, "ABLATION_PATH", str(tmp_path / "ablacao.json"))
    summary = tmp_path / "resumo.csv"
    summary.write_text("video,veiculos_na_linha\nC001.mov,8\nC002.mov,2\n", encoding="utf-8")
    monkeypatch.setattr(settings, "OFFLINE_VIDEO_SUMMARY", str(summary))

    def add(cat, ok, tid=None, cam="video:C001.mov", label=None, src="coco", pred=None, speed=None):
        db.add(DetectionModel(label=label or cat, category=cat, confidence=0.9, bbox=[0, 0, 1, 1],
                              camera_id=cam, source_model=src, is_correct=ok, track_id=tid,
                              pred_category=pred, pred_label=None, speed_kmh=speed))
    yield db, add
    db.close()


class TestRelatorio:

    def test_relatorio_por_evento_e_por_deteccao(self, report_env):
        from api.reporting import build_report
        db, add = report_env
        for i in range(3):
            add("vehicle", True, tid="1")                    # 1 evento, 3 registros
        add("vehicle", False, tid="2")
        add("helmet_violation", True, tid="5", src="helmet-live", label="BikesNoHelmets")
        add("helmet_ok", False, tid="6", src="helmet", label="BikesHelmets", pred="helmet_violation")
        add("person", None, tid="9")
        add("vehicle", None, speed=72.0)
        db.commit()

        ev = build_report(db, by="event")
        cls = {c["class"]: c for c in ev["classes"]}
        assert cls["vehicle"]["tp"] == 1 and cls["vehicle"]["fp"] == 1
        assert cls["helmet_violation"]["tp"] == 1 and cls["helmet_violation"]["fp"] == 1
        assert cls["person"]["pending"] == 1
        cm = ev["confusion_matrices"]["capacete"]
        i = cm["rows_predicted"].index("helmet_violation")
        assert cm["matrix"][i][cm["cols_actual"].index("helmet_ok")] == 1
        assert ev["speed"]["stats"]["n"] == 1 and "proxy" in ev["speed"]["label"]

        det = build_report(db, by="detection")
        assert {c["class"]: c for c in det["classes"]}["vehicle"]["tp"] == 3

    def test_gabarito_gera_revocacao_e_mae(self, report_env):
        from api.reporting import build_report, save_ground_truth
        db, add = report_env
        for t in range(3):
            add("helmet_violation", True, tid=str(t), src="helmet-live")
        db.commit()
        save_ground_truth({"camera_id": "video:C001.mov", "ground_truth_vehicle_count": 10,
                           "ground_truth_events": {"helmet_violation": 4}})
        save_ground_truth({"camera_id": "video:C002.mov", "ground_truth_vehicle_count": 2})
        r = build_report(db)
        hv = {c["class"]: c for c in r["classes"]}["helmet_violation"]
        g = hv["with_ground_truth"]
        assert g["cameras"] == ["video:C001.mov"] and g["fn"] == 1 and g["recall"] == 0.75
        assert g["pending_in_scope"] == 0 and g["f1"] == pytest.approx(2 * 1 * 0.75 / 1.75)
        assert hv["by_origin"][0]["origin"].startswith("vídeo")
        assert r["counting"]["n"] == 2 and r["counting"]["mae"] == 1.0

    def test_gabarito_substitui_mesma_camera(self, report_env, tmp_path):
        from api.reporting import load_ground_truth, save_ground_truth
        save_ground_truth({"camera_id": "x", "ground_truth_vehicle_count": 1, "created_at": "a"})
        save_ground_truth({"camera_id": "x", "ground_truth_vehicle_count": 5, "created_at": "a"})
        e = load_ground_truth()
        assert len(e) == 1 and e[0]["ground_truth_vehicle_count"] == 5
        assert json.loads((tmp_path / "gt.json").read_text())["schema"] == 1

    def test_origem_separa_lote_de_campo(self):
        from api.reporting import origin_breakdown, origin_of
        assert origin_of("lote:valid").startswith("lote") and origin_of("video:x.mov").startswith("vídeo")
        units = [{"pred": "h", "actual": "h", "correct": True, "camera_id": "lote:a"},
                 {"pred": "h", "actual": "fundo", "correct": False, "camera_id": "video:b"}]
        o = {x["origin"]: x for x in origin_breakdown(units, "h")}
        assert o["lote (imagens de dataset)"]["precision"] == 1.0
        assert o["vídeo gravado (campo)"]["precision"] == 0.0

    def test_export_csv_tem_config_e_metricas(self, report_env):
        from api.reporting import build_report, experiment_config, report_to_csv
        db, add = report_env
        add("vehicle", True, tid="1")
        db.commit()
        csv_text = report_to_csv(build_report(db), experiment_config())
        assert "secao,item,metrica,valor" in csv_text.splitlines()[0]
        assert "sha256" in csv_text and "precisao_%" in csv_text and "timestamp_utc" in csv_text
