"""Testes de scripts/exportar_validacao_campo.py (validação de campo a partir do log de auditoria)."""
import csv
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "exportar_validacao_campo.py"
_spec = importlib.util.spec_from_file_location("exportar_validacao_campo", _SCRIPT)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def _banco(tmp_path, eventos):
    db = tmp_path / "v.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE audit_log (id INTEGER PRIMARY KEY, timestamp TEXT, username TEXT, action TEXT, "
                "detail TEXT, ip TEXT)")
    for ts, acao, det in eventos:
        con.execute("INSERT INTO audit_log (timestamp, username, action, detail, ip) VALUES (?,?,?,?,?)",
                    (ts, "avaliador", acao, json.dumps(det), "10.0.0.1"))
    con.commit()
    con.close()
    return db


def _v(det, cat, ok, cls=None):
    return {"deteccao": det, "correta": ok, "categoria": cat, "classe_corrigida": cls or cat}


def test_ultimo_veredito_e_corte_na_ultima_limpeza_geral(tmp_path):
    db = _banco(tmp_path, [
        ("2026-12-08 10:00", "validation", _v("velha", "speed_violation", True)),       # apagada a seguir
        ("2026-12-08 11:00", "data_reset", {"camera_id": None, "registros_apagados": 10}),
        ("2026-12-09 10:00", "validation", _v("a", "helmet_violation", False)),
        ("2026-12-09 10:01", "validation", _v("a", "helmet_violation", True)),           # corrigida: vale esta
        ("2026-12-09 10:02", "data_reset", {"camera_id": "celular:x", "registros_apagados": 3}),  # parcial: ignora
        ("2026-12-09 10:03", "validation", _v("b", "vehicle", False, "truck")),
        ("2026-12-10 09:00", "data_reset", {"camera_id": None, "registros_apagados": 99}),  # depois de tudo
    ])
    linhas, inicio = ev.coletar(db)
    assert inicio == "2026-12-08 11:00"
    assert [(r["deteccao"], r["correta"]) for r in linhas] == [("a", True), ("b", False)]
    assert linhas[1]["classe_corrigida"] == "truck"
    todas, _ = ev.coletar(db, desde="")
    assert {r["deteccao"] for r in todas} == {"velha", "a", "b"}


def test_saida_sem_dados_pessoais_e_resumo_com_wilson(tmp_path):
    ev_ = [("2026-12-09 10:00", "validation", _v(f"h{i}", "helmet_violation", i >= 3)) for i in range(97)]
    ev_ += [("2026-12-09 11:00", "validation", _v("p1", "person", True)),
            ("2026-12-09 11:01", "validation", _v("v1", "vehicle", False))]
    db = _banco(tmp_path, ev_)
    saida = tmp_path / "out"
    assert ev.main(["--db", str(db), "--saida", str(saida)]) == 0
    texto = (saida / "validacao_campo.csv").read_text(encoding="utf-8")
    assert "avaliador" not in texto and "10.0.0.1" not in texto and "2026-12" not in texto
    rows = list(csv.DictReader(texto.splitlines()))
    assert rows[0].keys() == {"deteccao", "categoria", "correta", "classe_corrigida"}
    md = (saida / "resumo.md").read_text(encoding="utf-8")
    assert "| Sem capacete | 97 | 94 | 96,9% | 91,3–98,9% |" in md        # números da monografia
    assert "Detector geral (veículo + moto + pessoa)** | 2 | 1 |" in md


def test_wilson_e_banco_inexistente(tmp_path):
    lo, hi = ev.wilson(511, 513)
    assert round(lo, 3) == 0.986 and round(hi, 3) == 0.999
    with pytest.raises(SystemExit):
        ev.main(["--db", str(tmp_path / "nao_existe.db")])
