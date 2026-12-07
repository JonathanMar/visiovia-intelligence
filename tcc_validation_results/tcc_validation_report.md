# Relatório de Validação Experimental — VisioVia Intelligence

- **Instituição:** Instituto Federal do Sul de Minas Gerais (IFSULDEMINAS) — Campus Muzambinho
- **Curso:** Bacharelado em Ciência da Computação
- **Data da Coleta Experimental:** 05/10/2026 11:20:14
- **Sistema Avaliado:** VisioVia Intelligence (Monitoramento Viário por Visão Computacional)

---

## 1. Síntese das Métricas de Desempenho e Qualidade

| Métrica | Valor Medido | Critério de Referência | Situação |
|---|---|---|---|
| Acurácia (IoU >= 0,5) | 50.0% | >= 85,00% | Abaixo da meta |
| Precisão (Precision) | 50.0% | >= 85,00% | Abaixo da meta |
| Revogação (Recall) | 100.0% | >= 80,00% | Atendido |
| F1-Score | 0.6667 | >= 0,8000 | Abaixo da meta |
| Taxa de Processamento (Pipeline Vídeo) | 144.4 FPS | >= 15,0 FPS | Atendido |
| Latência Média por Quadro (Imagem) | 3.6 ms | < 66,6 ms | Atendido |
| Vazão de Escrita SQLite (WAL) | 78697.96 reg/s | >= 500,0 reg/s | Atendido |

---

## 2. Validação Quantitativa em Imagens

- **Total de Imagens Avaliadas:** 10
- **Matriz de Confusão Agregada (`IoU >= 0,5`):** Verdadeiros Positivos (`TP`) = `30`, Falsos Positivos (`FP`) = `30`, Falsos Negativos (`FN`) = `0`
- **Estatísticas de Latência por Imagem:** média `3.6 ms`, desvio padrão `1.09 ms`, mínimo `2.21 ms`, máximo `5.83 ms`, `p95` `5.1 ms`, `p99` `5.68 ms`
- **Taxa Média de Inferência:** `277.55 FPS`

### 2.1. Distribuição de Detecções por Rótulo e Categoria

- **Por Rótulo (`label_counts`):** `{"car": 10, "motorcycle": 20, "helmet": 20, "person": 10}`
- **Por Categoria (`category_counts`):** `{"vehicle": 10, "motorcycle": 20, "helmet": 20, "person": 10}`

### 2.2. Detalhamento por Amostra

| Arquivo | Latência (ms) | Detecções | Ground Truth | TP | FP | FN | Precisão | Revogação | F1-Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sample_traffic_01.jpg` | 5.83 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_02.jpg` | 3.91 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_03.jpg` | 4.13 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_04.jpg` | 3.07 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_05.jpg` | 2.34 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_06.jpg` | 2.21 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_07.jpg` | 2.21 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_08.jpg` | 4.13 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_09.jpg` | 3.99 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |
| `sample_traffic_10.jpg` | 4.21 | 6 | 3 | 3 | 3 | 0 | 50.0% | 100.0% | 0.6667 |

---

## 3. Validação em Fluxo de Vídeo

- **Arquivo de Entrada:** `/home/user01/Documents/codes/visiovia-intelligence/tcc_validation_results/samples/traffic_demo.mp4`
- **Arquivo Anotado Gerado:** `/home/user01/Documents/codes/visiovia-intelligence/tcc_validation_results/videos/annotated_traffic_demo.mp4`
- **Resolução:** `640x480`
- **Total de Quadros Processados:** 120
- **Total de Detecções Emitidas:** 720
- **Tempo Total de Execução:** 0.83 s
- **FPS de Inferência (puro):** 325.75 FPS
- **FPS Real do Pipeline (leitura + inferência + anotação + codificação MP4):** 144.4 FPS
- **Latência de Inferência por Quadro:** média `3.07 ms`, desvio padrão `0.95 ms`, mínimo `1.96 ms`, máximo `5.73 ms`, `p95` `4.47 ms`, `p99` `5.21 ms`
- **Detecções por Rótulo:** `{"car": 120, "motorcycle": 240, "helmet": 240, "person": 120}`
- **Detecções por Categoria:** `{"vehicle": 120, "motorcycle": 240, "helmet": 240, "person": 120}`

---

## 4. Benchmark de Persistência (SQLite WAL) e API REST

### 4.1. Banco de Dados SQLite (Write-Ahead Logging)

- **Registros Inseridos em Lote:** 2000
- **Tempo Total de Escrita:** 0.0254 s
- **Vazão de Escrita:** 78697.96 registros/s
- **Latência Média por Registro:** 0.013 ms
- **Latência de Consulta Agregada (`GROUP BY`):** 1.438 ms

### 4.2. Endpoints da API REST (FastAPI via `TestClient`, 20 requisições por rota)

| Endpoint | Método | Status HTTP | Média (ms) | Mínima (ms) | Máxima (ms) |
|---|---|---:|---:|---:|---:|
| `/health/live` | GET | `200` | 4.64 | 3.07 | 23.55 |
| `/health/ready` | GET | `503` | 4.46 | 3.35 | 6.07 |
| `/api/stats` | GET | `200` | 9.75 | 7.76 | 17.87 |
| `/api/timeline?hours=24` | GET | `200` | 5.62 | 4.8 | 7.24 |
| `/api/detections?limit=10` | GET | `200` | 8.65 | 6.74 | 11.42 |

---

## 5. Análise Técnica dos Resultados

1. **Comportamento de Acurácia e Precisão:** na ausência de pesos `.onnx` treinados no ambiente de benchmark, o validador utiliza o adaptador heurístico por faixas de cor (`ValidationDetectorAdapter`), o que explica a revogação de `100,0%` (`FN=0`) acompanhada por `30` falsos positivos (`FP=30`, precisão e acurácia de `50,0%` — abaixo da meta de `85,00%`). A homologação final de acurácia requer a execução sobre conjunto rotulado real com os modelos ONNX carregados.
2. **Desempenho Temporal e Persistência:** a latência média de inferência em CPU permaneceu abaixo de `4 ms` por quadro (`p99 <= 5,68 ms`) e o pipeline completo de vídeo com codificação MP4 atingiu `144,4 FPS`, superando o requisito mínimo de `15,0 FPS`. O SQLite em modo WAL sustentou inserção em lote acima de `78.000 registros/s` com consulta agregada em `1,438 ms`.
3. **Prontidão da API:** os endpoints operacionais responderam com status HTTP `200` e latência média inferior a `10 ms`, enquanto `/health/ready` retornou `503`, comportamento esperado quando os arquivos ONNX não estão presentes no disco.
