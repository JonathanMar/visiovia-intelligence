#!/usr/bin/env python3
"""Exporta a validação de campo (conferência humana das detecções) a partir do log de auditoria.

O banco guarda o veredito de cada conferência em `audit_log` (ação `validation`), mesmo depois que os registros
de detecção são apagados pelo botão "Limpar registros". Este script reconstrói o conjunto conferido a partir desse
log, sem nada que identifique pessoas: não exporta quem validou, IP, imagens nem horários.

Regra: vale o último veredito de cada detecção, considerando só as conferências feitas depois da última limpeza
geral (todas as câmeras) anterior à última conferência; as anteriores são de registros que já tinham sido apagados.
Use --desde para fixar outro início.

Uso:
    python scripts/exportar_validacao_campo.py --db caminho/visiovia.db [--saida validacao/campo] [--desde AAAA-MM-DD]

Saída: validacao_campo.csv (uma linha por detecção conferida) e resumo.md (precisão por classe, IC 95% de Wilson).
Só usa a biblioteca padrão e abre o banco somente para leitura.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

# Classes do detector geral (COCO); o resumo também as soma numa linha "detector geral".
GERAL = ("vehicle", "motorcycle", "person")
NOMES = {"helmet_violation": "Sem capacete", "seatbelt_violation": "Sem cinto", "phone_violation": "Celular",
         "vehicle": "Veículo", "motorcycle": "Moto", "person": "Pessoa", "speed_violation": "Velocidade (estim.)"}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Intervalo de Wilson para k sucessos em n (o mesmo de domain/evaluation.py)."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    meia = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centro - meia), min(1.0, centro + meia))


def inicio_padrao(con: sqlite3.Connection) -> str | None:
    """Última limpeza geral (camera_id nulo) antes da última conferência."""
    ultima = con.execute("SELECT max(timestamp) FROM audit_log WHERE action='validation'").fetchone()[0]
    if ultima is None:
        return None
    for ts, detalhe in con.execute("SELECT timestamp, detail FROM audit_log WHERE action='data_reset' "
                                   "AND timestamp < ? ORDER BY timestamp DESC", (ultima,)):
        try:
            if json.loads(detalhe or "{}").get("camera_id") is None:
                return ts
        except ValueError:
            continue
    return None


def coletar(db: Path, desde: str | None = None) -> tuple[list[dict], str | None]:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        inicio = desde if desde is not None else inicio_padrao(con)
        sql = "SELECT detail FROM audit_log WHERE action='validation'"
        args: tuple = ()
        if inicio:
            sql += " AND timestamp >= ?"
            args = (inicio,)
        ultimo: dict[str, dict] = {}
        for (detalhe,) in con.execute(sql + " ORDER BY timestamp, id", args):
            try:
                d = json.loads(detalhe or "{}")
            except ValueError:
                continue
            if not d.get("deteccao") or not d.get("categoria"):
                continue
            ultimo[d["deteccao"]] = {"deteccao": d["deteccao"], "categoria": d["categoria"],
                                     "correta": bool(d.get("correta")),
                                     "classe_corrigida": d.get("classe_corrigida") or ""}
    finally:
        con.close()
    linhas = sorted(ultimo.values(), key=lambda r: (r["categoria"], r["deteccao"]))
    return linhas, inicio


def resumo(linhas: list[dict], inicio: str | None) -> str:
    por: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in linhas:
        por[r["categoria"]][0] += 1
        por[r["categoria"]][1] += r["correta"]

    def linha(nome: str, n: int, k: int) -> str:
        lo, hi = wilson(k, n)
        p = f"{100 * k / n:.1f}%".replace(".", ",") if n else "—"
        ic = f"{100 * lo:.1f}–{100 * hi:.1f}%".replace(".", ",") if n else "—"
        return f"| {nome} | {n} | {k} | {p} | {ic} |"

    out = ["# Validação de campo — conferência humana", "",
           f"{len(linhas)} detecções conferidas"
           + (f" (conferências a partir de {inicio[:19]})." if inicio else "."), "",
           "Precisão = detecções marcadas corretas / conferidas. IC 95% de Wilson. Não há revocação: só as "
           "suspeitas levantadas pelo sistema foram conferidas.", "",
           "| Classe | Conferidas | Corretas | Precisão | IC 95% |", "|---|---|---|---|---|"]
    ordem = sorted(por, key=lambda c: (c in GERAL, c))
    for c in ordem:
        n, k = por[c]
        out.append(linha(NOMES.get(c, c), n, k))
    n_g = sum(por[c][0] for c in GERAL if c in por)
    if n_g:
        out.append(linha("**Detector geral (veículo + moto + pessoa)**", n_g, sum(por[c][1] for c in GERAL if c in por)))
    out += ["", "Cenas encenadas no Campus Muzambinho; os locais não são pontos críticos reais. Detalhes do protocolo: "
            "[docs/PROTOCOLO_AVALIACAO_TCC.md](../../docs/PROTOCOLO_AVALIACAO_TCC.md).", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, required=True, help="banco SQLite do serviço (visiovia.db)")
    ap.add_argument("--saida", type=Path, default=Path("validacao/campo"))
    ap.add_argument("--desde", help="considera só conferências a partir deste instante (padrão: automático)")
    a = ap.parse_args(argv)
    if not a.db.is_file():
        ap.error(f"banco não encontrado: {a.db}")
    linhas, inicio = coletar(a.db, a.desde)
    a.saida.mkdir(parents=True, exist_ok=True)
    with open(a.saida / "validacao_campo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["deteccao", "categoria", "correta", "classe_corrigida"])
        w.writeheader()
        for r in linhas:
            w.writerow({**r, "correta": int(r["correta"])})
    (a.saida / "resumo.md").write_text(resumo(linhas, inicio), encoding="utf-8")
    print(f"{len(linhas)} detecções conferidas. Saída em {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
