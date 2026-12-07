"""
build_validation_sheet.py — Monta validacao/planilha_validacao.xlsx a partir das saídas
de scripts/process_videos.py e da extração das Live Photos.

Colunas AMARELAS = preenchimento manual (gabarito humano).
Colunas CINZAS   = calculadas por fórmula (acerto, erro, precisão, recall).

Uso:
    python scripts/build_validation_sheet.py
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "videos_local" / "processados"
VAL = REPO / "validacao"
OUT = VAL / "planilha_validacao.xlsx"

FILL_IN = PatternFill("solid", fgColor="FFF2CC")   # amarelo: preencher
FORMULA = PatternFill("solid", fgColor="EDEDED")   # cinza: calculado
HEAD = PatternFill("solid", fgColor="1F4E78")
BOLD_WHITE = Font(bold=True, color="FFFFFF")


def header(ws, cols, widths):
    ws.append(cols)
    for i, w in enumerate(widths, 1):
        c = ws.cell(row=1, column=i)
        c.fill, c.font = HEAD, BOLD_WHITE
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[1].height = 45
    ws.freeze_panes = "A2"


def link(cell, target: Path, text: str):
    cell.value = text
    cell.hyperlink = str(target.relative_to(OUT.parent)) if target.is_relative_to(OUT.parent) else f"../{target.relative_to(REPO)}"
    cell.font = Font(color="0563C1", underline="single")


def sheet_instructions(wb):
    ws = wb.active
    ws.title = "Instruções"
    lines = [
        "VALIDAÇÃO DO VISIOVIA — gabarito humano × sistema",
        "",
        "Amarelo = você preenche.  Cinza = fórmula (não editar).",
        "",
        "1) Contagem (vídeos): abra o vídeo ANOTADO (link) e conte quantos veículos cruzam a LINHA",
        "   azul desenhada no vídeo (carro, moto, ônibus, caminhão, bicicleta). Anote em 'Manual'.",
        "   O acerto compara com o contador do sistema no fim do vídeo.",
        "2) Capacete (recortes): para cada recorte de moto, marque S se ALGUÉM na moto está sem",
        "   capacete, N se todos usam, ? se não dá para ver. '?' fica fora da métrica.",
        "   A coluna 'Modelo' será preenchida automaticamente quando o modelo de capacete estiver pronto.",
        "3) Fotos (falsos positivos): conte os veículos reais visíveis em cada foto. Detecção a mais",
        "   do sistema = falso positivo; a menos = não detectado.",
        "4) Modelos: métricas automáticas em conjuntos de teste públicos (Roboflow, CC BY 4.0)",
        "   sem vazamento — nenhuma foto de teste tem cópia no treino.",
        "",
        "Limitação declarada: vídeos com câmera na mão (celular). Velocidade NÃO é estimada nestes",
        "vídeos porque o movimento da câmera contamina o cálculo.",
    ]
    for ln in lines:
        ws.append([ln])
    ws["A1"].font = Font(bold=True, size=14)
    ws.column_dimensions["A"].width = 110


def sheet_counting(wb, resumo):
    ws = wb.create_sheet("Contagem (vídeos)")
    header(ws, ["Vídeo (anotado)", "Duração (s)", "Frames", "Sistema: veículos na linha",
                "MANUAL: veículos que cruzam a linha", "Erro absoluto", "Acerto (%)",
                "Sistema: motos na linha", "MANUAL: motos na linha", "Observações"],
           [34, 11, 9, 14, 16, 10, 10, 12, 12, 40])
    for i, v in enumerate(resumo["videos"], start=2):
        stem = Path(v["video"]).stem
        link(ws.cell(row=i, column=1), PROC / f"{stem}_anotado.mp4", " ".join(v["video"].split()))
        ws.cell(row=i, column=2, value=v["duracao_s"])
        ws.cell(row=i, column=3, value=v["frames"])
        ws.cell(row=i, column=4, value=v["veiculos_na_linha"])
        ws.cell(row=i, column=6, value=f'=IF(E{i}="","",ABS(D{i}-E{i}))')
        ws.cell(row=i, column=7, value=f'=IF(E{i}="","",IF(E{i}=0,IF(D{i}=0,1,0),MAX(0,1-ABS(D{i}-E{i})/E{i})))')
        ws.cell(row=i, column=8, value=v.get("cruzamentos_por_classe", {}).get("motorcycle", 0))
        for col in (5, 9, 10):
            ws.cell(row=i, column=col).fill = FILL_IN
        for col in (6, 7):
            ws.cell(row=i, column=col).fill = FORMULA
        ws.cell(row=i, column=7).number_format = "0.0%"
    last = len(resumo["videos"]) + 1
    t = last + 2
    ws.cell(row=t, column=1, value="TOTAL (vídeos com gabarito)").font = Font(bold=True)
    ws.cell(row=t, column=4, value=f'=SUMIF(E2:E{last},"<>",D2:D{last})')
    ws.cell(row=t, column=5, value=f"=SUM(E2:E{last})")
    ws.cell(row=t, column=6, value=f"=SUM(F2:F{last})")
    ws.cell(row=t, column=7, value=f'=IF(E{t}=0,"",MAX(0,1-F{t}/E{t}))')
    ws.cell(row=t, column=7).number_format = "0.0%"
    ws.cell(row=t + 1, column=1, value="Acerto global = 1 − Σ|sistema − manual| / Σ manual").font = Font(italic=True)
    for col in (4, 5, 6, 7):
        ws.cell(row=t, column=col).fill = FORMULA
        ws.cell(row=t, column=col).font = Font(bold=True)


def sheet_helmet(wb, resumo):
    ws = wb.create_sheet("Capacete (recortes)")
    header(ws, ["Recorte (abrir)", "Vídeo", "Track", "Tempo (s)",
                "MANUAL: alguém sem capacete? (S/N/?)", "MODELO: sem capacete? (S/N)", "Acerto"],
           [46, 30, 8, 9, 18, 18, 9])
    dv = DataValidation(type="list", formula1='"S,N,?"', allow_blank=True)
    ws.add_data_validation(dv)
    dst = VAL / "capacete_videos"
    dst.mkdir(parents=True, exist_ok=True)
    r = 2
    for v in resumo["videos"]:
        for c in v.get("recortes_moto", []):
            src = PROC / "capacete_recortes" / c["arquivo"]
            if not src.exists():
                continue
            shutil.copy2(src, dst / c["arquivo"])
            link(ws.cell(row=r, column=1), dst / c["arquivo"], c["arquivo"])
            ws.cell(row=r, column=2, value=" ".join(v["video"].split()))
            ws.cell(row=r, column=3, value=c["track_id"])
            ws.cell(row=r, column=4, value=c["t_s"])
            ws.cell(row=r, column=5).fill = FILL_IN
            dv.add(ws.cell(row=r, column=5))
            ws.cell(row=r, column=6).fill = FORMULA
            ws.cell(row=r, column=7, value=f'=IF(OR(E{r}="",E{r}="?",F{r}=""),"",IF(E{r}=F{r},1,0))')
            ws.cell(row=r, column=7).fill = FORMULA
            r += 1
    last = max(2, r - 1)
    s = r + 1
    rows = [
        ("Recortes válidos (S/N nos dois)", f"=COUNT(G2:G{last})"),
        ("Acurácia", f'=IF(B{s}=0,"",SUM(G2:G{last})/B{s})'),
        ("VP: sem capacete detectado", f'=COUNTIFS(E2:E{last},"S",F2:F{last},"S")'),
        ("FP: alarme falso", f'=COUNTIFS(E2:E{last},"N",F2:F{last},"S")'),
        ("FN: infração não detectada", f'=COUNTIFS(E2:E{last},"S",F2:F{last},"N")'),
        ("VN: com capacete, sem alarme", f'=COUNTIFS(E2:E{last},"N",F2:F{last},"N")'),
        ("Precisão (sem capacete)", f'=IF(B{s+2}+B{s+3}=0,"",B{s+2}/(B{s+2}+B{s+3}))'),
        ("Recall (sem capacete)", f'=IF(B{s+2}+B{s+4}=0,"",B{s+2}/(B{s+2}+B{s+4}))'),
    ]
    for k, (name, formula) in enumerate(rows):
        ws.cell(row=s + k, column=1, value=name).font = Font(bold=True)
        cell = ws.cell(row=s + k, column=2, value=formula)
        cell.fill = FORMULA
        if name.startswith(("Acurácia", "Precisão", "Recall")):
            cell.number_format = "0.0%"
    return r - 2


def sheet_photos(wb):
    ws = wb.create_sheet("Fotos (falsos positivos)")
    header(ws, ["Foto (abrir)", "Sistema: veículos detectados", "MANUAL: veículos reais visíveis",
                "Falsos positivos", "Não detectados", "Observações"], [22, 14, 16, 12, 12, 40])
    path = VAL / "fotos" / "deteccoes_fotos.csv"
    if not path.exists():
        return 0
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for i, row in enumerate(rows, start=2):
        link(ws.cell(row=i, column=1), VAL / "fotos" / "frames" / row["foto"], row["foto"])
        ws.cell(row=i, column=2, value=sum(int(row[k]) for k in ("car", "motorcycle", "bus", "truck")))
        ws.cell(row=i, column=3).fill = FILL_IN
        ws.cell(row=i, column=4, value=f'=IF(C{i}="","",MAX(0,B{i}-C{i}))').fill = FORMULA
        ws.cell(row=i, column=5, value=f'=IF(C{i}="","",MAX(0,C{i}-B{i}))').fill = FORMULA
        ws.cell(row=i, column=6).fill = FILL_IN
    last = len(rows) + 1
    t = last + 2
    ws.cell(row=t, column=1, value="TOTAL").font = Font(bold=True)
    for col, f in ((2, f"=SUM(B2:B{last})"), (3, f"=SUM(C2:C{last})"),
                   (4, f"=SUM(D2:D{last})"), (5, f"=SUM(E2:E{last})")):
        ws.cell(row=t, column=col, value=f).fill = FORMULA
    return len(rows)


def sheet_models(wb):
    ws = wb.create_sheet("Modelos (testes automáticos)")
    header(ws, ["Modelo", "Conjunto de teste", "Imagens", "Precisão", "Recall", "mAP50", "mAP50-95", "Observação"],
           [26, 44, 9, 10, 10, 10, 10, 60])
    data = [
        ["Cinto v1.0.0 (release atual)", "57 fotos não vistas por nenhum modelo", 57, 0.765, 0.650, 0.732, 0.378,
         "README anunciava mAP50 82,3% — inflado por vazamento treino/teste"],
        ["Cinto (retreino OpenCode, _05)", "mesmas 57 fotos", 57, 0.600, 0.525, 0.501, 0.238, "descartado"],
        ["Cinto v1.1.0 (split limpo)", "teste limpo (107 fotos originais)", 107, None, None, None, None, "PENDENTE: treino pausado"],
        ["Capacete (YOLO11s)", "teste limpo (181 imagens, 444 caixas)", 181, None, None, None, None, "PENDENTE: treino em andamento"],
    ]
    for row in data:
        ws.append(row)
    for r in range(2, len(data) + 2):
        for c in range(4, 8):
            ws.cell(row=r, column=c).number_format = "0.000"


def main():
    resumo = json.loads((PROC / "resumo.json").read_text(encoding="utf-8"))
    VAL.mkdir(exist_ok=True)
    wb = Workbook()
    sheet_instructions(wb)
    sheet_counting(wb, resumo)
    n_crops = sheet_helmet(wb, resumo)
    n_photos = sheet_photos(wb)
    sheet_models(wb)
    wb.save(OUT)
    print(f"ok → {OUT} | {len(resumo['videos'])} vídeos, {n_crops} recortes de moto, {n_photos} fotos")


if __name__ == "__main__":
    main()
