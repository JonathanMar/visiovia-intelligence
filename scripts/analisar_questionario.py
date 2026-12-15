#!/usr/bin/env python3
"""Análise do questionário de percepção (TCC), conforme o plano pré-definido em
docs/questionario/INSTRUMENTO_QUESTIONARIO.md (seção 5).

Uso:
    python scripts/analisar_questionario.py respostas.csv [--saida validacao/questionario]

Entrada: CSV baixado da planilha de respostas do Google Forms (Arquivo > Fazer download > CSV).
As colunas são reconhecidas pelo número no início do título ("5. ...", "17. ...").
Saída: tabelas em Markdown (relatorio.md) e CSV (likert.csv, frequencias.csv, multipla.csv).

Só usa a biblioteca padrão. Nenhuma média de escala Likert é calculada (dados ordinais).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

FREQ = ["Nunca", "Raramente", "Às vezes", "Frequentemente", "Sempre"]
LIKERT = ["Discordo totalmente", "Discordo", "Nem concordo nem discordo", "Concordo", "Concordo totalmente"]
FREQ_ITENS = [5, 6, 7, 8, 9, 10]
LIKERT_ITENS = [11, 12, 14, 15, 16, 17, 18, 19]
MULTI_ITENS = [20, 21]
# Opções iguais às de criar_formulario.gs. O Forms junta as marcações com ", " e algumas opções têm
# vírgula, por isso a contagem procura cada opção no texto em vez de dividir a string.
OPCOES = {
    20: ["Horários de maior movimento", "Pontos de travessia de pedestres mais usados",
         "Ocorrências de motociclistas sem capacete", "Ocorrências de contramão",
         "Ocorrências de velocidade inadequada", "Ocorrências de estacionamento irregular",
         "Evolução dos indicadores ao longo do semestre", "Nenhuma dessas seria útil"],
    21: ["Campanhas educativas", "Melhoria da sinalização (placas, faixas, pintura)",
         "Redutores de velocidade (lombadas, faixas elevadas)",
         "Orientação presencial por servidores ou vigilantes",
         "Painel eletrônico com mensagens educativas", "Nenhuma ação é necessária"],
}
ABERTOS = [13, 22]
TESTOU_ITEM = 23          # v3: testou a plataforma pelo link? (ausente nas respostas da v2)
TESTOU_ANTES = "Sim, antes"
HC_ITENS = [14, 15, 16, 17, 19]
MIN_CELULA = 5  # anonimato: nenhum grupo com menos de 5 pessoas é mostrado
Z = 1.959963984540054


# ---------------------------------------------------------------- estatística
def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + Z * Z / n
    centro = (p + Z * Z / (2 * n)) / den
    meia = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return (max(0.0, centro - meia), min(1.0, centro + meia))


def quantil(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def postos(xs: list[float]) -> list[float]:
    ordem = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(ordem):
        j = i
        while j + 1 < len(ordem) and xs[ordem[j + 1]] == xs[ordem[i]]:
            j += 1
        media = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[ordem[k]] = media
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = postos(x), postos(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def mann_whitney(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """U, p bilateral (aprox. normal com correção de empates e de continuidade) e efeito r = |z|/√N."""
    n1, n2 = len(a), len(b)
    r = postos(a + b)
    u1 = sum(r[:n1]) - n1 * (n1 + 1) / 2
    n = n1 + n2
    empates = Counter(a + b).values()
    t = sum(c**3 - c for c in empates)
    var = n1 * n2 / 12 * ((n + 1) - t / (n * (n - 1)))
    if var <= 0:
        return (u1, 1.0, 0.0)
    z = (abs(u1 - n1 * n2 / 2) - 0.5) / math.sqrt(var)
    p = math.erfc(max(z, 0) / math.sqrt(2))
    return (u1, p, abs(z) / math.sqrt(n))


def mediana_iiq(xs: list[float]) -> str:
    if not xs:
        return "—"
    f = lambda v: f"{v:g}".replace(".", ",")
    return f"{f(quantil(xs, .5))} ({f(quantil(xs, .25))}–{f(quantil(xs, .75))})"


def pct(k: int, n: int) -> str:
    return "—" if n == 0 else f"{100 * k / n:.1f}%".replace(".", ",")


def ic(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return "—" if n == 0 else f"{100 * lo:.1f}–{100 * hi:.1f}".replace(".", ",")


# ---------------------------------------------------------------- leitura
def mapear_colunas(cabecalho: list[str]) -> dict[int, int]:
    m: dict[int, int] = {}
    for i, titulo in enumerate(cabecalho):
        g = re.match(r"\s*(\d{1,2})\.\s", titulo)
        if g:
            m[int(g.group(1))] = i
    return m


def ler(caminho: Path) -> tuple[list[str], list[list[str]]]:
    with caminho.open(encoding="utf-8-sig", newline="") as f:
        linhas = list(csv.reader(f))
    return linhas[0], linhas[1:]


def codificar(valor: str, escala: list[str]) -> int | None:
    v = valor.strip()
    return escala.index(v) + 1 if v in escala else None


# ---------------------------------------------------------------- análise
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--saida", type=Path, default=Path("validacao/questionario"))
    args = ap.parse_args()

    cab, linhas = ler(args.csv)
    col = mapear_colunas(cab)
    faltando = [q for q in [1, 2, 3, 4, *FREQ_ITENS, *LIKERT_ITENS, *MULTI_ITENS] if q not in col]
    if faltando:
        raise SystemExit(f"Colunas não encontradas para as perguntas: {faltando}")

    # O Forms só envia com as 4 caixas de consentimento marcadas; filtra mesmo assim.
    i_cons = next((i for i, t in enumerate(cab) if t.strip() == "Consentimento"), None)
    validas = [
        r for r in linhas
        if i_cons is None or all(d in r[i_cons] for d in ("18 anos", "Li e entendi", "inteligência artificial", "Concordo"))
    ]
    n = len(validas)
    args.saida.mkdir(parents=True, exist_ok=True)
    md: list[str] = []
    sha = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    md += [
        "# Questionário de percepção — resultados",
        "",
        f"Arquivo: `{args.csv.name}` (SHA-256 `{sha[:16]}…`). Respostas na planilha: {len(linhas)}; válidas: **{n}**.",
        "",
    ]
    i_ts = 0 if cab and cab[0].lower().startswith(("carimbo", "timestamp")) else None
    if i_ts is not None and validas:
        datas = sorted(r[i_ts] for r in validas if r[i_ts])
        md += [f"Período (carimbo do Forms): {datas[0]} a {datas[-1]}.", ""]

    # Perfil
    md += ["## Perfil", ""]
    for q, nome in [(1, "Vínculo"), (2, "Faixa etária"), (3, "Dias por semana"), (4, "Modo de circulação")]:
        cont = Counter(r[col[q]].strip() or "(vazio)" for r in validas)
        pequenos = sum(v for v in cont.values() if v < MIN_CELULA)
        md += [f"**{nome}**", "", "| Categoria | n | % |", "|---|---|---|"]
        for cat, k in cont.most_common():
            if k >= MIN_CELULA:
                md.append(f"| {cat} | {k} | {pct(k, n)} |")
        if pequenos:
            md.append(f"| Outras categorias (cada uma com n < {MIN_CELULA}) | {pequenos} | {pct(pequenos, n)} |")
        md.append("")

    # Frequências observadas
    md += ["## Condutas observadas nos últimos 30 dias", "",
           "| Item | n | Nunca | Raramente | Às vezes | Frequentemente | Sempre | Freq.+Sempre (IC 95%) | Mediana (IIQ) | Não sei |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    freq_csv = []
    for q in FREQ_ITENS:
        vals = [codificar(r[col[q]], FREQ) for r in validas]
        xs = [v for v in vals if v is not None]
        nq = len(xs)
        nao_sei = sum(1 for r in validas if r[col[q]].strip().startswith("Não sei"))
        c = Counter(xs)
        alto = c[4] + c[5]
        med = mediana_iiq(xs)
        titulo = cab[col[q]].split("?")[0]
        md.append(f"| {titulo} | {nq} | " + " | ".join(pct(c[k], nq) for k in range(1, 6))
                  + f" | {pct(alto, nq)} ({ic(alto, nq)}) | {med} | {nao_sei} |")
        freq_csv.append([q, nq, *[c[k] for k in range(1, 6)], nao_sei])
    md.append("")

    # Likert (Tabela 9)
    md += ["## Tabela 9 — Concordância com as afirmações", "",
           "| Afirmação | n | Concordam % (IC 95%) | Neutros % | Discordam % | Mediana (IIQ) | Não se aplica |",
           "|---|---|---|---|---|---|---|"]
    likert_csv = []
    codigos: dict[int, list[int | None]] = {}
    for q in LIKERT_ITENS:
        vals = [codificar(r[col[q]], LIKERT) for r in validas]
        codigos[q] = vals
        xs = [v for v in vals if v is not None]
        nq = len(xs)
        na = sum(1 for r in validas if r[col[q]].strip().startswith("Não se aplica"))
        c = Counter(xs)
        conc, neu, disc = c[4] + c[5], c[3], c[1] + c[2]
        med = mediana_iiq(xs)
        md.append(f"| {cab[col[q]]} | {nq} | {pct(conc, nq)} ({ic(conc, nq)}) | {pct(neu, nq)} | {pct(disc, nq)} | {med} | {na} |")
        likert_csv.append([q, nq, *[c[k] for k in range(1, 6)], na])
    md += ["", "Concordam: 4 e 5; discordam: 1 e 2. \"Não se aplica\" fica fora do n.", ""]

    # Múltipla resposta
    md += ["## Múltipla escolha (percentual de respondentes; a soma passa de 100%)", ""]
    multi_csv = []
    for q in MULTI_ITENS:
        respostas = [r[col[q]] for r in validas]
        marcadas = [[op for op in OPCOES[q] if op in s] for s in respostas]
        cont = Counter(op for ms in marcadas for op in ms)
        inconsist = sum(1 for ms in marcadas if len(ms) > 1 and any(op.startswith("Nenhuma") for op in ms))
        md += [f"**{cab[col[q]]}**", "", "| Opção | n | % (IC 95%) |", "|---|---|---|"]
        for op, k in cont.most_common():
            md.append(f"| {op} | {k} | {pct(k, n)} ({ic(k, n)}) |")
            multi_csv.append([q, op, k, n])
        if inconsist:
            md.append(f"| (inconsistente: \"nenhuma\" junto de outra opção) | {inconsist} | — |")
        md.append("")

    # Comparações planejadas
    md += ["## Comparações planejadas", ""]
    modo = [r[col[4]].strip() for r in validas]
    a = [v for v, m in zip(codigos[11], modo) if v is not None and m == "A pé"]
    b = [v for v, m in zip(codigos[11], modo) if v is not None and m and m != "A pé"]
    if len(a) >= 10 and len(b) >= 10:
        u, p, r_ef = mann_whitney(a, b)
        md.append(f"- **H-a** (item 11, a pé × veículo): n = {len(a)} × {len(b)}; medianas {quantil(a, .5):g} × "
                  f"{quantil(b, .5):g}; U = {u:.1f}; p = {p:.3f}; r = {r_ef:.2f}.")
    else:
        md.append(f"- **H-a**: grupos pequenos (n = {len(a)} × {len(b)}; mínimo 10 cada). Apenas descritivo.")
    pares = [(x, y) for x, y in zip(codigos[17], codigos[18]) if x is not None and y is not None]
    if len(pares) >= 10:
        rho = spearman([p[0] for p in pares], [p[1] for p in pares])
        md.append(f"- **H-b** (17 apoio × 18 privacidade): ρ de Spearman = {rho:.2f} (n = {len(pares)}). "
                  "Correlação positiva forte sugere aquiescência.")
    else:
        md.append(f"- **H-b**: n = {len(pares)} (< 10). Apenas descritivo.")
    if TESTOU_ITEM in col:
        resp = [r[col[TESTOU_ITEM]].strip() for r in validas]
        cont = Counter(x or "(vazio, v2)" for x in resp)
        md.append("- **Item 23** (testou a plataforma): " + "; ".join(
            f"{k}: {v} ({pct(v, n)})" if v >= MIN_CELULA else f"{k}: n < {MIN_CELULA}" for k, v in cont.most_common()) + ".")
        antes = [x.startswith(TESTOU_ANTES) for x in resp]
        for q in HC_ITENS:
            a = [v for v, t, x in zip(codigos[q], antes, resp) if v is not None and x and t]
            b = [v for v, t, x in zip(codigos[q], antes, resp) if v is not None and x and not t]
            if len(a) >= 10 and len(b) >= 10:
                u, p, r_ef = mann_whitney(a, b)
                md.append(f"  - **H-c** (item {q}, testou antes × não): n = {len(a)} × {len(b)}; medianas "
                          f"{quantil(a, .5):g} × {quantil(b, .5):g}; U = {u:.1f}; p = {p:.3f}; r = {r_ef:.2f} (exploratória).")
            else:
                md.append(f"  - **H-c** (item {q}): grupos pequenos (n = {len(a)} × {len(b)}). Apenas descritivo.")
    md.append("")

    # Abertas: só a contagem; a análise temática é manual.
    md += ["## Questões abertas", ""]
    for q in ABERTOS:
        if q in col:
            k = sum(1 for r in validas if r[col[q]].strip())
            md.append(f"- {cab[col[q]]}: {k} respostas (análise temática manual; o texto das respostas não é publicado, pois o termo de consentimento prevê divulgação só agregada).")
    md.append("")
    with (args.saida / "abertas.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pergunta", "resposta", "tema (preencher)"])
        for q in ABERTOS:
            if q in col:
                for r in validas:
                    if r[col[q]].strip():
                        w.writerow([q, r[col[q]].strip(), ""])

    (args.saida / "relatorio.md").write_text("\n".join(md), encoding="utf-8")
    for nome, cab_csv, dados in [
        ("frequencias.csv", ["item", "n", "nunca", "raramente", "as_vezes", "frequentemente", "sempre", "nao_sei"], freq_csv),
        ("likert.csv", ["item", "n", "dt", "d", "neutro", "c", "ct", "nao_se_aplica"], likert_csv),
        ("multipla.csv", ["item", "opcao", "k", "n"], multi_csv),
    ]:
        with (args.saida / nome).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(cab_csv)
            w.writerows(dados)
    print(f"{n} respostas válidas. Relatório em {args.saida / 'relatorio.md'}")


if __name__ == "__main__":
    main()
