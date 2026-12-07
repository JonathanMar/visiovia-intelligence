# VisioVia Intelligence

**Plataforma de Monitoramento Viário Baseada em Visão Computacional, Rastreamento de Objetos e Inferência ONNX em Borda**

> Trabalho de Conclusão de Curso (TCC) — Bacharelado em Ciência da Computação
>
> Instituto Federal de Educação, Ciência e Tecnologia do Sul de Minas Gerais (IFSULDEMINAS) — Campus Muzambinho

---

## 1. Visão Geral e Escopo Técnico

O **VisioVia Intelligence** é um sistema de análise automatizada de tráfego viário projetado para execução em CPU (ambiente de borda ou servidor local sem dependência de GPU dedicada), utilizando modelos de detecção de objetos exportados para **ONNX Runtime**, rastreamento espaço-temporal por centróides (*Centroid Tracking*), estimativa de velocidade por **radar virtual** com linha de contagem configurável, persistência transacional em **SQLite (modo WAL)** e exposição de métricas via **API REST (FastAPI)** e **Server-Sent Events (SSE)**.

O núcleo operacional do sistema está implementado no serviço [inference-service](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/main.py), desenvolvido em Python 3.10+ com tipagem validada por Pydantic v2, processamento concorrente via `multiprocessing` e interface web para inspeção, calibração de parâmetros e validação humana das detecções.

---

## 2. Stack Tecnológica e Dependências

Dependências principais de execução definidas em [requirements.txt](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/requirements.txt):

| Componente | Tecnologia / Biblioteca | Versão | Finalidade |
|---|---|---|---|
| API Web e SSE | FastAPI / Uvicorn | `0.111.0` / `0.30.1` | Endpoints REST, streaming SSE e servidor ASGI |
| Motor de Inferência | ONNX Runtime (CPU) | `1.18.0` | Execução de modelos `.onnx` via `CPUExecutionProvider` |
| Visão Computacional | OpenCV (`opencv-python-headless`) / NumPy | `4.9.0.80` / `1.26.4` | Decodificação de mídia, pré-processamento, letterbox e anotações |
| Persistência | SQLAlchemy / SQLite (WAL) | `2.0.30` | Mapeamento ORM e armazenamento local de eventos |
| Configuração e Logs | Pydantic / `pydantic-settings` / `structlog` | `2.7.4` / `2.3.1` / `24.2.0` | Validação de configurações via ambiente e logs estruturados |
| Qualidade e Testes | `pytest`, `pytest-cov`, `httpx`, `ruff`, `mypy`, `bandit` | — | Definidos em [requirements-dev.txt](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/requirements-dev.txt) |

---

## 3. Arquitetura do Sistema

### 3.1. Estrutura do Repositório

```text
visiovia-intelligence/
├── run_dashboard.sh                        # Inicialização automatizada em ambiente local (.venv)
├── scripts/
│   └── run-dashboard-dev.sh                # Inicialização em modo dashboard-only (sem workers RTSP)
├── tcc_validation_results/                 # Artefatos e relatórios gerados pela suíte de validação
└── vision-platform/
    ├── services/
    │   ├── inference-service/              # Serviço principal ativo (API, workers, detectores e UI)
    │   │   ├── api/                        # Rotas FastAPI (health, stats, live, upload)
    │   │   ├── core/                       # Settings (Pydantic) e configuração de logging
    │   │   ├── infrastructure/             # Banco SQLite, detectores ONNX/PT/COCO/Road, RTSP e storage
    │   │   ├── static/                     # Interface web (Chart.js, ECharts, SSE)
    │   │   └── workers/                    # Processos paralelos do pipeline em background
    │   ├── alert-service/                  # Diretório reservado para expansão futura (sem implementação)
    │   ├── analytics-service/              # Diretório reservado para expansão futura (sem implementação)
    │   ├── api-gateway/                    # Diretório reservado para expansão futura (sem implementação)
    │   └── tracking-service/               # Diretório reservado para expansão futura (sem implementação)
    ├── ml/                                 # Scripts de validação experimental e geração de relatórios
    ├── infra/docker/                       # Manifestos Docker Compose (dev e edge)
    ├── shared/                             # Schemas Pydantic compartilhados
    └── tests/                              # Testes unitários e de integração
```

### 3.2. Fluxos de Execução Implementados

O [inference-service](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/main.py) opera por meio de dois fluxos complementares:

1. **Pipeline Contínuo em Background (`ENABLE_BACKGROUND_PIPELINE=true`)**:
   Gerenciado pelo ciclo de vida `lifespan` do FastAPI com cinco processos independentes via `multiprocessing.Process` e filas limitadas (`mp.Queue`) para descarte de quadros antigos (*drop-oldest*) e contenção de latência:

   ```text
   [Stream RTSP via FFmpeg / rtsp://dummy]
          │
          ▼
   [capture_worker] ── frame_queue (maxsize=2) ──► [primary_worker]
                                                    │ 1. FRAME_SKIP (1 a cada N)
                                                    │ 2. RoadDetector (pista + ROI)
                                                    │ 3. COCODetector (YOLOv8n)
                                                    │ 4. Ajuste de coordenadas p/ frame original
                                  ┌─────────────────┼─────────────────┐
                                  ▼                 ▼                 ▼
                        detection_queue     moto_queue (4)     vehicle_queue (4)
                         (maxsize=200)    (crop moto +30%)    (crop veículo +20% + metadados)
                                  │                 │                 │
                                  │                 ▼                 ▼
                                  │          [helmet_worker]   [seatbelt_worker]
                                  │          (ONNX capacete)   (ONNX cinto + remapeamento)
                                  │                 │                 │
                                  │                 └────────┬────────┘
                                  │                          ▼ (frame=None, mesmo frame_id)
                                  └──────────────────► [persistence_worker]
                                                             │ lote até 50 itens
                                                             ▼
                                                  [SQLite WAL + JPEGs /data/frames]
   ```

2. **Pipeline Interativo sob Demanda (`/api/live` e `/api/upload`)**:
   - **Modo Ao Vivo ([api/live.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/api/live.py)):** executa em thread dedicada (`threading.Thread`) sobre fontes de vídeo gravadas (`VIDEOS_DIR`, identificadas como `video:<arquivo>`), fluxos externos (`yt-dlp`) ou câmera sintética (`ALLOW_SYNTHETIC_DEMO`). Aplica `COCODetector`, rastreamento via `CentroidTracker`, radar virtual de velocidade, gravação seletiva no banco (imediata para infrações/travessias com `source_model="radar-crossing"` e cooldown de `3,0 s` para demais detecções) e transmissão de quadros anotados em Base64 via SSE.
   - **Modo Upload ([api/upload.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/api/upload.py)):** permite submissão assíncrona de imagens (pipeline simples ou completo) e arquivos de vídeo MP4/AVI/MOV/MKV com `frame_skip` configurável.

---

## 4. Modelos de Visão Computacional e Contratos de Inferência

Parâmetros padrão definidos em [core/settings.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/core/settings.py) e nas classes detectoras:

| Estágio | Arquivo / Classe | Modelo Esperado | Tensor de Entrada | Saída / Classes | Pós-processamento |
|---|---|---|---|---|---|
| Detecção Primária | [coco_detector.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/infrastructure/detectors/coco_detector.py) (`COCODetector`) | `yolov8n.onnx` | `[1, 3, 640, 640]` (letterbox, pad `114`) | `[1, 84, 8400]` — 8 classes monitoradas (`0: person`, `1: bicycle`, `2: car`, `3: motorcycle`, `5: bus`, `7: truck`, `9: traffic light`, `11: stop sign`) | Threshold por classe (`0.40` pessoa/sinalização, `0.25` veículos) + NMS IoU `0.45` |
| Segmentação de Pista | [road_detector.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/infrastructure/detectors/road_detector.py) (`RoadDetector`) | `road.onnx` (ou fallback morfológico HSV) | `[1, 3, 1024, 1024]` | Máscara binária da pista + `road_bbox` + `counting_line_roi` (`COUNTING_LINE_Y=0.7 ± 0.15`) | Fallback HSV (`S < 50`, `40 < V < 200`, morfologia `15×15`) quando modelo ausente |
| Capacete | [helmet_worker.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/workers/helmet_worker.py) (`ONNXDetector`) | `helmet.onnx` | `[1, 3, 416, 416]` | `0: BikesHelmets` (`motorcycle`), `1: BikesNoHelmets` (`helmet_violation`) | Limiar `CONFIDENCE_THRESHOLD = 0.5` |
| Cinto de Segurança | [seatbelt_worker.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/workers/seatbelt_worker.py) (`ONNXDetector`, `allow_mock=False`) | `seatbelt.onnx` | `[1, 3, 640, 640]` (BGR→RGB, letterbox, pad `114`) | `[1, 6, 8400]` (`xywh` em pixels) — `0: person_without_seatbelt` (`seatbelt_violation`), `1: person_with_seatbelt` (`seatbelt_ok`) | Reversão de letterbox + NMS class-aware IoU `0.45` + remapeamento por `crop_bbox` e `orig_shape` |

---

## 5. Formulação Matemática (Radar Virtual e Indicadores de Tráfego)

### 5.1. Rastreamento e Radar Virtual ([api/live.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/api/live.py))

- **Associação entre quadros (`CentroidTracker`):** utiliza matriz de distâncias euclidianas entre centróides ativos e novas detecções, com distância máxima de associação `max_distance = 90` pixels e expiração após `max_disappeared = 15` quadros sem correspondência.
- **Estimativa de velocidade:** dado o deslocamento em pixels $\Delta d_{\text{px}} = \sqrt{(x_t - x_{t-1})^2 + (y_t - y_{t-1})^2}$ entre os instantes $t_{t-1}$ e $t_t$ (com $\Delta t = \max(0{,}001,\, t_t - t_{t-1})$, utilizando o relógio do vídeo em arquivos gravados ou o relógio do sistema em fluxos ao vivo), a altura do quadro $H_{\text{frame}}$ e a calibração física equivalente à altura visível da cena $d_{\text{m}}$ (`dist_meters`):

  $$\Delta d_{\text{m}} = \Delta d_{\text{px}} \cdot \frac{d_{\text{m}}}{H_{\text{frame}}}, \qquad v_{\text{inst}} = 3{,}6 \cdot \frac{\Delta d_{\text{m}}}{\Delta t} \;\; [\text{km/h}]$$

- **Suavização Exponencial Adaptativa (EMA):** para atenuar oscilações de centróide causadas por variações de *bounding box*:

  $$v_t = \alpha \cdot v_{\text{inst}} + (1 - \alpha) \cdot v_{t-1}, \qquad \alpha = \begin{cases} 0{,}7 & \text{se } n \le 5 \text{ quadros rastreados} \\ 0{,}3 & \text{se } n > 5 \text{ quadros rastreados} \end{cases}$$

  Valores resultantes são limitados ao teto de $180{,}0\text{ km/h}$ para descarte de espúrios de associação. Veículos com $v_t > v_{\max}$ recebem a categoria `speed_violation`.
- **Linha virtual de contagem (orientação arbitrária):** a travessia de um objeto entre $Q_1 = (x_{t-1}, y_{t-1})$ e $Q_2 = (x_t, y_t)$ sobre o segmento de gatilho $P_1P_2$ é verificada pelo teste de interseção de segmentos via orientação anti-horária (CCW), contabilizando cada `track_id` uma única vez (`counted_ids`).

### 5.2. Indicadores Analíticos e Referências Nacionais ([api/stats.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/api/stats.py) e [static/index.html](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/static/index.html))

- **Estimativa de Emissão de $\text{CO}_2$:** aproximação baseada em fatores de referência da CETESB ($0{,}150\text{ kg/km}$ para veículos leves e $0{,}080\text{ kg/km}$ para motocicletas).
- **Headway Médio Estimado:** $h = \frac{3600}{q}$ (em segundos), onde $q$ é o volume contabilizado (`vehicle_counter`).
- **Comparativo com Benchmarks Nacionais Configurados:** conformidade no uso de capacete (referência SENATRAN: $94{,}5\%$), taxa de infração de velocidade (referência DNIT: $4{,}2\%$), uso de cinto de segurança (referência SENATRAN: $79{,}4\%$) e emissão média por veículo (referência: $145{,}0\text{ g/km}$).
- **Nível de Serviço (LOS A–F):** classificado na interface web em faixas operacionais com base no volume de veículos contabilizado (A até 500; B até 1.500; C até 3.000; D até 5.000; E até 8.000; F acima de 8.000).
- **Métricas de Radar:** velocidade média, mínima, máxima e percentil 95 (`p95_speed_kmh`), além da acurácia empírica obtida via validação humana (`is_correct`).

---

## 6. Persistência e Interface da API

### 6.1. Banco de Dados SQLite ([database.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/infrastructure/database/database.py) e [models.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/infrastructure/database/models.py))

As detecções são armazenadas na tabela `detections` (`id`, `timestamp`, `label`, `category`, `confidence`, `bbox` em JSON normalizado `[0, 1]`, `camera_id`, `source_model`, `frame_path`, `is_correct`, `track_id`, `speed_kmh`). Na inicialização, o SQLite é configurado com `journal_mode=WAL`, `synchronous=NORMAL`, `cache_size=-64000` (64 MB), `temp_store=MEMORY`, `mmap_size=268435456` (256 MB) e `busy_timeout=5000` (5 s).

### 6.2. Endpoints Expostos

| Grupo | Método | Rota | Descrição |
|---|---|---|---|
| Saúde | `GET` | `/health/live` | Sonda de disponibilidade do processo ASGI (`200`) |
| Saúde | `GET` | `/health/ready` | Verifica acesso ao SQLite e presença dos arquivos `MODEL_PATH` e `COCO_MODEL_PATH` (`200` ou `503`) |
| Painel | `GET` | `/` | Interface web principal ([static/index.html](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/services/inference-service/static/index.html)) |
| Métricas | `GET` | `/api/stats` | Consolidado de detecções, resumo por categoria, radar (`avg`/`min`/`max`/`p95`), acurácia TCC e benchmarks |
| Métricas | `GET` | `/api/timeline` | Série horária de detecções (`hours` entre 1 e 168) |
| Métricas | `GET` | `/api/timeline/speed` | Série horária de velocidade média e contagem (`hours` entre 1 e 168) |
| Métricas | `GET` | `/api/heatmap` | Matriz de ocorrência por dia da semana (0–6) e hora (0–23) |
| Métricas | `GET` | `/api/cameras/comparison` | Comparativo agregado por `camera_id` (detecções, infrações, confiança média e acurácia) |
| Métricas | `GET` | `/api/violations/speeders` | Top `N` registros ordenados por `speed_kmh` decrescente |
| Detecções | `GET` | `/api/detections` | Lista paginada/filtrada por `category` e `camera_id` |
| Detecções | `POST` | `/api/detections/{detection_id}/feedback` | Registra validação humana (`is_correct: bool`) |
| Detecções | `GET` | `/api/frames/{detection_id}` | Retorna o snapshot JPEG associado ao registro |
| Sistema | `POST` | `/api/reset` | Remove registros do banco (global ou por `camera_id`) |
| Ao Vivo | `GET` | `/api/live/cameras` | Lista fontes configuradas (câmeras externas, vídeos em `VIDEOS_DIR` e demo sintético se habilitado) |
| Ao Vivo | `POST` | `/api/live/start` | Inicia thread de processamento ao vivo para `camera_id` |
| Ao Vivo | `POST` | `/api/live/stop` | Interrompe a sessão ao vivo em andamento |
| Ao Vivo | `GET` | `/api/live/status` | Retorna FPS, quadros processados, resolução e estado da sessão |
| Ao Vivo | `GET` | `/api/live/stream` | Fluxo SSE com quadro anotado em JPEG Base64 e lista de detecções |
| Ao Vivo | `POST` | `/api/live/line` | Atualiza em tempo real as coordenadas normalizadas `(x1, y1, x2, y2)` da linha virtual |
| Ao Vivo | `POST` | `/api/live/speed` | Atualiza `max_speed` (km/h) e `dist_meters` (m) |
| Upload | `POST` | `/api/upload/image` | Processa imagem avulsa com `COCODetector` |
| Upload | `POST` | `/api/upload/image/full` | Processa imagem com estágios COCO, capacete e cinto |
| Upload | `POST` | `/api/upload/video` | Inicia thread em background para processamento de vídeo (`frame_skip` 1–30) |
| Upload | `GET` | `/api/upload/status` | Consulta progresso do processamento de vídeo |
| Upload | `POST` | `/api/upload/video/cancel` | Cancela processamento de vídeo em andamento |

---

## 7. Execução e Testes

### 7.1. Modos de Execução Local

- **Modo Dashboard-only (sem pipeline RTSP em background e sem câmera sintética):**
  ```bash
  ./scripts/run-dashboard-dev.sh 8000
  ```
- **Execução completa com script auxiliar:**
  ```bash
  ./run_dashboard.sh
  ```
- **Execução direta via Uvicorn:**
  ```bash
  cd vision-platform/services/inference-service
  export RTSP_URL="rtsp://usuario:senha@ip:554/stream"
  uvicorn main:app --host 0.0.0.0 --port 8000
  ```

### 7.2. Suíte de Testes Automatizados

Os testes localizam-se em [vision-platform/tests/](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/tests/):
- Unitários: [test_postprocessing.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/tests/unit/test_postprocessing.py), [test_tracker.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/tests/unit/test_tracker.py), [test_seatbelt_onnx.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/tests/unit/test_seatbelt_onnx.py), [test_primary_worker.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/tests/unit/test_primary_worker.py), [test_dashboard_mode.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/tests/unit/test_dashboard_mode.py) e [test_recorded_video.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/tests/unit/test_recorded_video.py).
- Integração: [test_api.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/tests/integration/test_api.py).

Execução a partir da raiz do repositório:

```bash
export PYTHONPATH="$PWD/vision-platform/services/inference-service"
export RTSP_URL="rtsp://test:test@localhost/stream"
python -m pytest -v vision-platform/tests/
```

---

## 8. Síntese dos Resultados Experimentais Registrados (`tcc_validation_results/`)

Os dados brutos armazenados em [tcc_validation_metrics.json](file:///home/user01/Documents/codes/visiovia-intelligence/tcc_validation_results/tcc_validation_metrics.json) (gerados por [validate_tcc.py](file:///home/user01/Documents/codes/visiovia-intelligence/vision-platform/ml/validate_tcc.py) em `05/10/2026` utilizando o gerador sintético `DemoDataGenerator` e o adaptador heurístico `ValidationDetectorAdapter`, sem modelos `.onnx` carregados) apresentam os seguintes resultados medidos:

| Experimento | Condição / Volume | Métricas Registradas |
|---|---|---|
| Validação em Imagens (sintéticas) | 10 imagens (`640×480`), `IoU >= 0,5` | `TP=30`, `FP=30`, `FN=0`; Precisão `50,0%`; Revocação `100,0%`; F1-Score `0,6667`; Acurácia `50,0%`; Latência média `3,6 ms` (`dp=1,09 ms`, `p95=5,1 ms`, `p99=5,68 ms`), `277,55 FPS` |
| Validação em Vídeo (`traffic_demo.mp4`) | 120 quadros (`640×480`), 720 detecções | Tempo total `0,83 s`; Latência média de inferência `3,07 ms` (`dp=0,95 ms`, `p95=4,47 ms`, `p99=5,21 ms`); Taxa de inferência `325,75 FPS`; Vazão completa com codificação MP4 `144,4 FPS` |
| Benchmark SQLite (modo WAL) | Inserção em lote de 2.000 registros | Tempo total `0,0254 s`; Vazão de escrita `78.697,96 reg/s` (`0,013 ms/reg`); Latência de consulta agregada `1,438 ms` |
| Benchmark API REST (`TestClient`) | 20 requisições por rota | `/health/live` (`200`, média `4,64 ms`); `/health/ready` (`503` por ausência de modelos ONNX, média `4,46 ms`); `/api/stats` (`200`, média `9,75 ms`); `/api/timeline?hours=24` (`200`, média `5,62 ms`); `/api/detections?limit=10` (`200`, média `8,65 ms`) |

> **Observação metodológica:** os 30 falsos positivos registrados na avaliação de imagens decorrem do adaptador heurístico por cor utilizado na ausência de pesos ONNX (que gera caixas espúrias na faixa central em 100% das amostras sintéticas), mantendo precisão em `50,0%` abaixo da meta de `85,0%` estipulada para modelos reais treinados. Os detalhes por imagem e por classe constam em [tcc_validation_report.md](file:///home/user01/Documents/codes/visiovia-intelligence/tcc_validation_results/tcc_validation_report.md) e [tcc_validation_report.html](file:///home/user01/Documents/codes/visiovia-intelligence/tcc_validation_results/tcc_validation_report.html).
