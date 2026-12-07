import json
from datetime import datetime
from typing import Any, Dict, Optional


def _status_gte(value: Optional[float], target: float) -> str:
    if value is None:
        return "Não avaliado"
    return "Atendido" if float(value) >= target else "Abaixo da meta"


def _status_lte(value: Optional[float], target: float) -> str:
    if value is None:
        return "Não avaliado"
    return "Atendido" if float(value) <= target else "Acima do limite"


class ReportGenerator:
    """
    Gerador de relatórios experimentais de validação para Trabalho de Conclusão de Curso
    (Bacharelado em Ciência da Computação — IFSULDEMINAS, Campus Muzambinho).
    """

    @staticmethod
    def generate_markdown_report(
        data: Dict[str, Any],
        output_file: str = "tcc_validation_report.md",
        execution_timestamp: Optional[str] = None,
    ) -> str:
        timestamp = execution_timestamp or datetime.now().strftime("%d/%m/%Y %H:%M:%S")

        img_results = data.get("image_validation", {})
        vid_results = data.get("video_validation", {})
        db_results = data.get("db_benchmark", {})
        api_results = data.get("api_benchmark", {})
        overall_m = img_results.get("overall_metrics") or {}

        perf_img = img_results.get("performance", {})
        perf_vid = vid_results.get("performance", {})

        acc = overall_m.get("accuracy_percentage")
        prec = overall_m.get("precision_percentage")
        rec = overall_m.get("recall_percentage")
        f1 = overall_m.get("f1_score")

        fps_img = perf_img.get("fps")
        fps_vid_infer = perf_vid.get("fps")
        fps_vid_real = perf_vid.get("real_pipeline_fps")
        fps_eval = fps_vid_real if fps_vid_real is not None else (fps_vid_infer if fps_vid_infer is not None else fps_img)
        lat_img = perf_img.get("avg_latency_ms")
        db_tput = db_results.get("write_throughput_records_per_sec")

        tp = overall_m.get("true_positives", 0)
        fp = overall_m.get("false_positives", 0)
        fn = overall_m.get("false_negatives", 0)

        def _fmt(val: Any, suffix: str = "") -> str:
            return f"{val}{suffix}" if val is not None else "N/D"

        md = f"""# Relatório de Validação Experimental — VisioVia Intelligence

- **Instituição:** Instituto Federal do Sul de Minas Gerais (IFSULDEMINAS) — Campus Muzambinho
- **Curso:** Bacharelado em Ciência da Computação
- **Data da Coleta Experimental:** {timestamp}
- **Sistema Avaliado:** VisioVia Intelligence (Monitoramento Viário por Visão Computacional)

---

## 1. Síntese das Métricas de Desempenho e Qualidade

| Métrica | Valor Medido | Critério de Referência | Situação |
|---|---|---|---|
| Acurácia (IoU >= 0,5) | {_fmt(acc, '%')} | >= 85,00% | {_status_gte(acc, 85.0)} |
| Precisão (Precision) | {_fmt(prec, '%')} | >= 85,00% | {_status_gte(prec, 85.0)} |
| Revogação (Recall) | {_fmt(rec, '%')} | >= 80,00% | {_status_gte(rec, 80.0)} |
| F1-Score | {_fmt(f1)} | >= 0,8000 | {_status_gte(f1, 0.8)} |
| Taxa de Processamento (Pipeline Vídeo) | {_fmt(fps_eval, ' FPS')} | >= 15,0 FPS | {_status_gte(fps_eval, 15.0)} |
| Latência Média por Quadro (Imagem) | {_fmt(lat_img, ' ms')} | < 66,6 ms | {_status_lte(lat_img, 66.6)} |
| Vazão de Escrita SQLite (WAL) | {_fmt(db_tput, ' reg/s')} | >= 500,0 reg/s | {_status_gte(db_tput, 500.0)} |

---

## 2. Validação Quantitativa em Imagens

- **Total de Imagens Avaliadas:** {img_results.get('total_images_processed', 0)}
- **Matriz de Confusão Agregada (`IoU >= 0,5`):** Verdadeiros Positivos (`TP`) = `{tp}`, Falsos Positivos (`FP`) = `{fp}`, Falsos Negativos (`FN`) = `{fn}`
- **Estatísticas de Latência por Imagem:** média `{perf_img.get('avg_latency_ms', 0)} ms`, desvio padrão `{perf_img.get('std_latency_ms', 0)} ms`, mínimo `{perf_img.get('min_latency_ms', 0)} ms`, máximo `{perf_img.get('max_latency_ms', 0)} ms`, `p95` `{perf_img.get('p95_latency_ms', 0)} ms`, `p99` `{perf_img.get('p99_latency_ms', 0)} ms`
- **Taxa Média de Inferência:** `{perf_img.get('fps', 0)} FPS`

### 2.1. Distribuição de Detecções por Rótulo e Categoria

- **Por Rótulo (`label_counts`):** `{json.dumps(img_results.get('label_counts', {}), ensure_ascii=False)}`
- **Por Categoria (`category_counts`):** `{json.dumps(img_results.get('category_counts', {}), ensure_ascii=False)}`
"""

        details = img_results.get("details") or []
        if details:
            md += "\n### 2.2. Detalhamento por Amostra\n\n"
            md += "| Arquivo | Latência (ms) | Detecções | Ground Truth | TP | FP | FN | Precisão | Revogação | F1-Score |\n"
            md += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
            for item in details:
                m = item.get("metrics") or {}
                md += (
                    f"| `{item.get('filename', 'N/D')}` "
                    f"| {item.get('latency_ms', 'N/D')} "
                    f"| {item.get('total_detections', 0)} "
                    f"| {m.get('total_ground_truth', 'N/D')} "
                    f"| {m.get('true_positives', 'N/D')} "
                    f"| {m.get('false_positives', 'N/D')} "
                    f"| {m.get('false_negatives', 'N/D')} "
                    f"| {_fmt(m.get('precision_percentage'), '%')} "
                    f"| {_fmt(m.get('recall_percentage'), '%')} "
                    f"| {m.get('f1_score', 'N/D')} |\n"
                )

        md += f"""
---

## 3. Validação em Fluxo de Vídeo

- **Arquivo de Entrada:** `{vid_results.get('video_input', 'N/D')}`
- **Arquivo Anotado Gerado:** `{vid_results.get('video_output', 'N/D')}`
- **Resolução:** `{vid_results.get('resolution', 'N/D')}`
- **Total de Quadros Processados:** {vid_results.get('frames_processed', 0)}
- **Total de Detecções Emitidas:** {vid_results.get('total_detections', 0)}
- **Tempo Total de Execução:** {vid_results.get('total_elapsed_seconds', 0)} s
- **FPS de Inferência (puro):** {perf_vid.get('fps', 0)} FPS
- **FPS Real do Pipeline (leitura + inferência + anotação + codificação MP4):** {perf_vid.get('real_pipeline_fps', 0)} FPS
- **Latência de Inferência por Quadro:** média `{perf_vid.get('avg_latency_ms', 0)} ms`, desvio padrão `{perf_vid.get('std_latency_ms', 0)} ms`, mínimo `{perf_vid.get('min_latency_ms', 0)} ms`, máximo `{perf_vid.get('max_latency_ms', 0)} ms`, `p95` `{perf_vid.get('p95_latency_ms', 0)} ms`, `p99` `{perf_vid.get('p99_latency_ms', 0)} ms`
- **Detecções por Rótulo:** `{json.dumps(vid_results.get('label_counts', {}), ensure_ascii=False)}`
- **Detecções por Categoria:** `{json.dumps(vid_results.get('category_counts', {}), ensure_ascii=False)}`

---

## 4. Benchmark de Persistência (SQLite WAL) e API REST

### 4.1. Banco de Dados SQLite (Write-Ahead Logging)

- **Registros Inseridos em Lote:** {db_results.get('num_records', 0)}
- **Tempo Total de Escrita:** {db_results.get('write_total_seconds', 0)} s
- **Vazão de Escrita:** {db_results.get('write_throughput_records_per_sec', 0)} registros/s
- **Latência Média por Registro:** {db_results.get('avg_write_latency_ms_per_record', 0)} ms
- **Latência de Consulta Agregada (`GROUP BY`):** {db_results.get('read_query_latency_ms', 0)} ms

### 4.2. Endpoints da API REST (FastAPI via `TestClient`, 20 requisições por rota)
"""

        if api_results.get("endpoints"):
            md += "\n| Endpoint | Método | Status HTTP | Média (ms) | Mínima (ms) | Máxima (ms) |\n"
            md += "|---|---|---:|---:|---:|---:|\n"
            for ep in api_results["endpoints"]:
                md += (
                    f"| `{ep['endpoint']}` "
                    f"| {ep['method']} "
                    f"| `{ep['status_code']}` "
                    f"| {ep['avg_latency_ms']} "
                    f"| {ep.get('min_latency_ms', 'N/D')} "
                    f"| {ep.get('max_latency_ms', 'N/D')} |\n"
                )
        else:
            md += f"\n- **Status:** {api_results.get('status', 'N/D')} ({api_results.get('message', 'Sem dados')})\n"

        md += """
---

## 5. Análise Técnica dos Resultados

1. **Comportamento de Acurácia e Precisão:** na ausência de pesos `.onnx` treinados no ambiente de benchmark, o validador utiliza o adaptador heurístico por faixas de cor (`ValidationDetectorAdapter`), o que explica a revogação de `100,0%` (`FN=0`) acompanhada por `30` falsos positivos (`FP=30`, precisão e acurácia de `50,0%` — abaixo da meta de `85,00%`). A homologação final de acurácia requer a execução sobre conjunto rotulado real com os modelos ONNX carregados.
2. **Desempenho Temporal e Persistência:** a latência média de inferência em CPU permaneceu abaixo de `4 ms` por quadro (`p99 <= 5,68 ms`) e o pipeline completo de vídeo com codificação MP4 atingiu `144,4 FPS`, superando o requisito mínimo de `15,0 FPS`. O SQLite em modo WAL sustentou inserção em lote acima de `78.000 registros/s` com consulta agregada em `1,438 ms`.
3. **Prontidão da API:** os endpoints operacionais responderam com status HTTP `200` e latência média inferior a `10 ms`, enquanto `/health/ready` retornou `503`, comportamento esperado quando os arquivos ONNX não estão presentes no disco.
"""

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(md)

        return output_file

    @staticmethod
    def generate_html_report(
        data: Dict[str, Any],
        output_file: str = "tcc_validation_report.html",
        execution_timestamp: Optional[str] = None,
    ) -> str:
        timestamp = execution_timestamp or datetime.now().strftime("%d/%m/%Y %H:%M:%S")

        img_results = data.get("image_validation", {})
        vid_results = data.get("video_validation", {})
        db_results = data.get("db_benchmark", {})
        api_results = data.get("api_benchmark", {})
        overall_m = img_results.get("overall_metrics") or {}

        perf_img = img_results.get("performance", {})
        perf_vid = vid_results.get("performance", {})

        accuracy = overall_m.get("accuracy_percentage")
        precision = overall_m.get("precision_percentage")
        recall = overall_m.get("recall_percentage")
        f1 = overall_m.get("f1_score")
        tp = overall_m.get("true_positives", 0)
        fp = overall_m.get("false_positives", 0)
        fn = overall_m.get("false_negatives", 0)

        fps_vid_real = perf_vid.get("real_pipeline_fps")
        fps_infer = perf_vid.get("fps", perf_img.get("fps"))
        latency = perf_img.get("avg_latency_ms")
        db_throughput = db_results.get("write_throughput_records_per_sec")
        db_read_ms = db_results.get("read_query_latency_ms", "N/D")

        def _badge(status_text: str) -> str:
            ok = status_text == "Atendido"
            cls = "badge-ok" if ok else "badge-warn"
            return f'<span class="badge {cls}">{status_text}</span>'

        acc_status = _status_gte(accuracy, 85.0)
        prec_status = _status_gte(precision, 85.0)
        rec_status = _status_gte(recall, 80.0)
        fps_eval = fps_vid_real if fps_vid_real is not None else fps_infer
        fps_status = _status_gte(fps_eval, 15.0)
        db_status = _status_gte(db_throughput, 500.0)

        details_rows = ""
        for item in img_results.get("details") or []:
            m = item.get("metrics") or {}
            details_rows += f"""
                <tr>
                    <td><code>{item.get('filename', 'N/D')}</code></td>
                    <td>{item.get('latency_ms', 'N/D')} ms</td>
                    <td>{item.get('total_detections', 0)}</td>
                    <td>{m.get('total_ground_truth', 'N/D')}</td>
                    <td>{m.get('true_positives', 'N/D')}</td>
                    <td>{m.get('false_positives', 'N/D')}</td>
                    <td>{m.get('false_negatives', 'N/D')}</td>
                    <td>{m.get('precision_percentage', 'N/D')}%</td>
                    <td>{m.get('recall_percentage', 'N/D')}%</td>
                    <td>{m.get('f1_score', 'N/D')}</td>
                </tr>"""

        api_rows = ""
        if api_results.get("endpoints"):
            for ep in api_results["endpoints"]:
                sc = ep["status_code"]
                sc_cls = "badge-ok" if 200 <= sc < 300 else "badge-warn"
                api_rows += f"""
                <tr>
                    <td><code>{ep['endpoint']}</code></td>
                    <td>{ep['method']}</td>
                    <td><span class="badge {sc_cls}">{sc}</span></td>
                    <td>{ep['avg_latency_ms']} ms</td>
                    <td>{ep.get('min_latency_ms', 'N/D')} ms</td>
                    <td>{ep.get('max_latency_ms', 'N/D')} ms</td>
                </tr>"""

        html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <title>Relatório Experimental TCC — VisioVia Intelligence</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background-color: #0f172a;
            color: #e2e8f0;
            margin: 0;
            padding: 32px;
            line-height: 1.5;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{
            background: #1e293b;
            padding: 24px;
            border-radius: 8px;
            border-left: 5px solid #38bdf8;
            margin-bottom: 24px;
        }}
        .header h1 {{ margin: 0 0 8px 0; color: #f8fafc; font-size: 22px; }}
        .header p {{ margin: 4px 0; color: #94a3b8; font-size: 14px; }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 28px;
        }}
        .card {{
            background-color: #1e293b;
            padding: 18px;
            border-radius: 8px;
            border: 1px solid #334155;
        }}
        .card-title {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }}
        .card-value {{ font-size: 28px; font-weight: 700; color: #38bdf8; margin: 8px 0 4px 0; }}
        .card-sub {{ font-size: 12px; color: #cbd5e1; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: #1e293b;
            border-radius: 8px;
            overflow: hidden;
            margin-bottom: 28px;
        }}
        th, td {{
            padding: 11px 14px;
            text-align: left;
            border-bottom: 1px solid #334155;
            font-size: 13px;
        }}
        th {{ background-color: #334155; color: #f8fafc; font-weight: 600; }}
        .badge {{
            padding: 3px 9px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: 600;
            display: inline-block;
        }}
        .badge-ok {{ background: #14532d; color: #86efac; }}
        .badge-warn {{ background: #78350f; color: #fde68a; }}
        .section-title {{
            font-size: 17px;
            color: #f8fafc;
            margin: 26px 0 12px 0;
            border-bottom: 1px solid #334155;
            padding-bottom: 6px;
        }}
        code {{ background: #0f172a; padding: 2px 6px; border-radius: 4px; font-size: 12px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Relatório de Validação Experimental — VisioVia Intelligence</h1>
            <p><strong>IFSULDEMINAS — Campus Muzambinho</strong> | Bacharelado em Ciência da Computação</p>
            <p>Data da coleta experimental: {timestamp}</p>
        </div>

        <div class="metrics-grid">
            <div class="card">
                <div class="card-title">Acurácia / Precisão (Imagens)</div>
                <div class="card-value">{accuracy if accuracy is not None else 'N/D'}%</div>
                <div class="card-sub">TP={tp}, FP={fp}, FN={fn} | F1={f1 if f1 is not None else 'N/D'}</div>
            </div>
            <div class="card">
                <div class="card-title">Revogação (Recall)</div>
                <div class="card-value">{recall if recall is not None else 'N/D'}%</div>
                <div class="card-sub">Precisão medida: {precision if precision is not None else 'N/D'}%</div>
            </div>
            <div class="card">
                <div class="card-title">Vazão em Vídeo (Pipeline)</div>
                <div class="card-value">{fps_vid_real if fps_vid_real is not None else 'N/D'} FPS</div>
                <div class="card-sub">Inferência pura: {fps_infer if fps_infer is not None else 'N/D'} FPS | Média imagem: {latency if latency is not None else 'N/D'} ms</div>
            </div>
            <div class="card">
                <div class="card-title">Persistência SQLite WAL</div>
                <div class="card-value">{db_throughput if db_throughput is not None else 'N/D'} reg/s</div>
                <div class="card-sub">Leitura agregada: {db_read_ms} ms</div>
            </div>
        </div>

        <div class="section-title">1. Avaliação Consolidada frente aos Critérios de Referência</div>
        <table>
            <thead>
                <tr>
                    <th>Componente Avaliado</th>
                    <th>Resultado Medido</th>
                    <th>Critério de Referência</th>
                    <th>Situação</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Detecção de Objetos (Acurácia)</td>
                    <td>Acurácia: {accuracy}% | Precisão: {precision}% | F1: {f1}</td>
                    <td>&gt;= 85,00%</td>
                    <td>{_badge(acc_status)}</td>
                </tr>
                <tr>
                    <td>Sensibilidade de Detecção (Recall)</td>
                    <td>{recall}% (TP={tp}, FN={fn})</td>
                    <td>&gt;= 80,00%</td>
                    <td>{_badge(rec_status)}</td>
                </tr>
                <tr>
                    <td>Processamento de Vídeo em Tempo Real</td>
                    <td>{fps_vid_real} FPS reais ({perf_vid.get('avg_latency_ms', 'N/D')} ms/quadro, p99={perf_vid.get('p99_latency_ms', 'N/D')} ms)</td>
                    <td>&gt;= 15,0 FPS</td>
                    <td>{_badge(fps_status)}</td>
                </tr>
                <tr>
                    <td>Persistência de Dados (SQLite WAL)</td>
                    <td>{db_throughput} reg/s ({db_results.get('num_records', 0)} reg em {db_results.get('write_total_seconds', 'N/D')} s)</td>
                    <td>&gt;= 500,0 reg/s</td>
                    <td>{_badge(db_status)}</td>
                </tr>
            </tbody>
        </table>

        <div class="section-title">2. Detalhamento das Amostras de Imagem</div>
        <table>
            <thead>
                <tr>
                    <th>Arquivo</th>
                    <th>Latência</th>
                    <th>Predições</th>
                    <th>Ground Truth</th>
                    <th>TP</th>
                    <th>FP</th>
                    <th>FN</th>
                    <th>Precisão</th>
                    <th>Revogação</th>
                    <th>F1-Score</th>
                </tr>
            </thead>
            <tbody>{details_rows}
            </tbody>
        </table>

        <div class="section-title">3. Benchmark de Latência da API REST (FastAPI)</div>
        <table>
            <thead>
                <tr>
                    <th>Endpoint</th>
                    <th>Método</th>
                    <th>Status HTTP</th>
                    <th>Latência Média</th>
                    <th>Mínima</th>
                    <th>Máxima</th>
                </tr>
            </thead>
            <tbody>{api_rows}
            </tbody>
        </table>
    </div>
</body>
</html>
"""

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html)

        return output_file
