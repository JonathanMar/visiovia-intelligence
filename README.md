# VisioVia Intelligence

**Plataforma de Monitoramento Viário Baseada em Visão Computacional, Rastreamento de Objetos e Inferência ONNX em Borda**

> Trabalho de Conclusão de Curso (TCC) — Bacharelado em Ciência da Computação
>
> Instituto Federal de Educação, Ciência e Tecnologia do Sul de Minas Gerais (IFSULDEMINAS) — Campus Muzambinho

---

## 1. Visão Geral e Escopo Técnico

O **VisioVia Intelligence** é um sistema de análise automatizada de tráfego viário projetado para execução em CPU (ambiente de borda ou servidor local sem dependência de GPU dedicada), utilizando modelos de detecção de objetos exportados para **ONNX Runtime**, rastreamento espaço-temporal por centróides (*Centroid Tracking*), estimativa de velocidade por **radar virtual** com linha de contagem configurável, persistência transacional em **SQLite (modo WAL)** e exposição de métricas via **API REST (FastAPI)** e **Server-Sent Events (SSE)**.

O núcleo operacional do sistema está implementado no serviço [inference-service](vision-platform/services/inference-service/main.py), desenvolvido em Python 3.10+ com tipagem validada por Pydantic v2, processamento concorrente via `multiprocessing` e interface web para inspeção, calibração de parâmetros e validação humana das detecções.

### 1.1. O que o sistema faz

| Grupo | Eventos (categoria no banco) | Como | CTB |
|---|---|---|---|
| Equipamentos | sem capacete (`helmet_violation`), sem cinto (`seatbelt_violation`) | modelos ONNX próprios sobre o recorte de cada veículo rastreado, com votação | arts. 244, I e 167 |
| Circulação | contramão (`wrong_way_violation`), velocidade **estimada** (`speed_violation`, proxy) | linha virtual com sentido + rastreador | arts. 186 e 218 |
| Zonas desenhadas | estacionamento proibido, veículo na calçada, sem preferência ao pedestre, parado na faixa | polígonos + tempo de permanência sobre o rastreador | arts. 181, 193, 214 e 182 |
| Linhas de regra | conversão/retorno proibido, não parou no PARE | linhas independentes da contagem | arts. 207/206 e 208 |
| Lotação | moto com mais de um passageiro | pessoas associadas à moto, por votação | art. 231, VII |

Todos os eventos são **suspeitas para validação humana** (fila de validação, precisão com IC 95% de Wilson),
não autuações. As regras de zona, linhas e lotação não usam modelo novo. A justificativa de cada escolha e as
infrações descartadas estão em [docs/NOVAS_INFRACOES_TCC.md](docs/NOVAS_INFRACOES_TCC.md).

O painel tem dois modos, escolhidos no cabeçalho e lembrados pelo navegador: **Operação** (padrão, para o uso
diário: câmera ao vivo primeiro, indicadores, ocorrências para conferir e gráficos, sem jargão) e **Banca (validação)**,
com tudo da avaliação do TCC (acurácia, P95, radar, médias nacionais, desempenho dos modelos, relatório científico,
gabarito, lote de datasets e parâmetros do modelo cinemático). `?modo=banca` na URL abre direto no modo da banca.

O painel exige **login** com papéis (administrador, operador, leitor), sessões seguras, bloqueio por tentativas e
auditoria. Cada validação guarda o avaliador ([docs/AUTENTICACAO.md](docs/AUTENTICACAO.md)).

Documentação do TCC:

- [docs/PROTOCOLO_AVALIACAO_TCC.md](docs/PROTOCOLO_AVALIACAO_TCC.md): protocolo de avaliação, com as definições
  operacionais dos 12 eventos;
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md): ficha dos modelos e licenças;
- [docs/NOVAS_INFRACOES_TCC.md](docs/NOVAS_INFRACOES_TCC.md): análise crítica das infrações e desempenho (FPS);
- [docs/AUTENTICACAO.md](docs/AUTENTICACAO.md): login, papéis e segurança;
- [docs/RESULTADO_IMPLEMENTACAO_TCC.md](docs/RESULTADO_IMPLEMENTACAO_TCC.md): relatório científico e ablação;
- [docs/questionario/](docs/questionario/): questionário de percepção (instrumento e análise).

---

## 2. Stack Tecnológica e Dependências

Dependências principais de execução definidas em [requirements.txt](vision-platform/services/inference-service/requirements.txt):

| Componente | Tecnologia / Biblioteca | Versão | Finalidade |
|---|---|---|---|
| API Web e SSE | FastAPI / Uvicorn | `0.111.0` / `0.30.1` | Endpoints REST, streaming SSE e servidor ASGI |
| Motor de Inferência | ONNX Runtime (CPU) | `1.18.0` | Execução de modelos `.onnx` via `CPUExecutionProvider` |
| Visão Computacional | OpenCV (`opencv-python-headless`) / NumPy | `4.9.0.80` / `1.26.4` | Decodificação de mídia, pré-processamento, letterbox e anotações |
| Persistência | SQLAlchemy / SQLite (WAL) | `2.0.30` | Mapeamento ORM e armazenamento local de eventos |
| Configuração e Logs | Pydantic / `pydantic-settings` / `structlog` | `2.7.4` / `2.3.1` / `24.2.0` | Validação de configurações via ambiente e logs estruturados |
| Login | `hashlib.scrypt` + `secrets` (biblioteca padrão) | — | Hash de senhas e tokens de sessão, sem dependência externa |
| Qualidade e Testes | `pytest`, `pytest-cov`, `httpx`, `ruff`, `mypy`, `bandit` | — | Definidos em [requirements-dev.txt](vision-platform/services/inference-service/requirements-dev.txt) |

---

## 3. Arquitetura do Sistema

### 3.1. Estrutura do Repositório

```text
visiovia-intelligence/
├── run_dashboard.sh                        # Inicialização automatizada em ambiente local (.venv)
├── docs/                                   # Protocolo, model card, infrações, login e questionário do TCC
├── scripts/
│   ├── run-dashboard-dev.sh                # Inicialização em modo dashboard-only (sem workers RTSP)
│   ├── gerenciar_usuarios.py               # Usuários pelo terminal (primeiro admin, redefinir senha, desbloquear)
│   ├── ablation_eventos.py                 # Ablação das regras de contagem e capacete
│   ├── analisar_questionario.py            # Análise do questionário de percepção
│   └── process_videos.py / line_events.py  # Processamento offline dos vídeos de campo
├── tcc_validation_results/                 # Artefatos e relatórios gerados pela suíte de validação
├── validacao/                              # Gabarito por vídeo, listas das fotos de teste limpas, ablação e zonas por câmera
├── models_local/                           # Pesos ONNX (não versionados), exportações da validação e conjuntos de teste
└── vision-platform/
    ├── services/
    │   ├── inference-service/              # Serviço principal ativo (API, workers, detectores e UI)
    │   │   ├── api/                        # Rotas FastAPI (auth, health, stats, live, upload, batch, reporting, model_metrics, test_sets)
    │   │   ├── core/                       # Settings, logging, segurança (senhas/tokens) e middleware de login
    │   │   ├── domain/                     # Regras puras: linhas virtuais, zonas/linhas de regra, métricas de avaliação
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

O [inference-service](vision-platform/services/inference-service/main.py) opera por meio de dois fluxos complementares:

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
   - **Modo Ao Vivo ([api/live.py](vision-platform/services/inference-service/api/live.py)):** executa em thread dedicada (`threading.Thread`) sobre fontes de vídeo gravadas (`VIDEOS_DIR`, identificadas como `video:<arquivo>`), fluxos externos (`yt-dlp`) ou câmera sintética (`ALLOW_SYNTHETIC_DEMO`). Aplica `COCODetector`, rastreamento via `CentroidTracker`, radar virtual de velocidade, gravação seletiva no banco (imediata para infrações/travessias com `source_model="radar-crossing"` e cooldown de `3,0 s` para demais detecções) e transmissão de quadros anotados em Base64 via SSE.
   - **Linhas virtuais com sentido de circulação ([domain/line_crossing.py](vision-platform/services/inference-service/domain/line_crossing.py)):** cada linha registra no máximo um evento por (linha, `track_id`), com margem de histerese. O sentido da travessia é rotulado na imagem (descendo/subindo ou para a direita/para a esquerda). Quando o operador define o sentido permitido (`/api/live/direction`), a travessia no sentido oposto gera `wrong_way_violation` (`source_model="line-wrong-way"`). O `CameraMotionGuard` mede o fluxo óptico (Lucas-Kanade) apenas no fundo da imagem, fora das caixas, e suspende os eventos quando a câmera (celular na mão) se move.
   - **Capacete e cinto por objeto rastreado ([helmet_live.py](vision-platform/services/inference-service/infrastructure/detectors/helmet_live.py)):** `LiveHelmetChecker` (motos) e `LiveSeatbeltChecker` (carros, caminhões e ônibus) analisam o recorte de cada `track_id` a cada `N` quadros e só confirmam a infração após uma votação mínima (`LIVE_HELMET_MIN_VOTES`), registrando uma infração por veículo (`helmet-live`/`seatbelt-live`).
   - **Zonas, linhas de regra e lotação ([domain/zone_rules.py](vision-platform/services/inference-service/domain/zone_rules.py)):** o operador desenha sobre o vídeo polígonos (proibido estacionar, calçada/canteiro, faixa de pedestres) e linhas de regra (conversão proibida, PARE), salvos por câmera em `validacao/zonas.json` (`GET/POST /api/live/zones`). Usa o ponto de apoio do veículo (borda inferior da caixa), tempo de permanência e histórico de parada; tudo pausa com a câmera em movimento. A moto com 3 ou mais ocupantes é avaliada por votação. As regras gravam um registro por (infração, objeto) com `source_model="zone-rules"`.
   - **Tempo real × todos os quadros:** em vídeo gravado, a caixa "Tempo real" do painel (`/api/live/start?realtime=true`) pula quadros para tocar na velocidade real. Desmarcada, o sistema processa todos os quadros e os resultados são idênticos entre execuções; use assim nas rodadas de validação. A gravação de JPEG/SQLite roda em thread separada.
   - **Modo Upload ([api/upload.py](vision-platform/services/inference-service/api/upload.py)):** processa imagens avulsas (COCO e, com `full_pipeline`, capacete e cinto na imagem inteira e nos recortes de motos/veículos via [specialists.py](vision-platform/services/inference-service/infrastructure/detectors/specialists.py)) e arquivos de vídeo MP4/AVI/MOV/MKV com `frame_skip` configurável.
   - **Processamento em lote ([api/batch.py](vision-platform/services/inference-service/api/batch.py)):** processa uma pasta inteira (selecionada no navegador ou por caminho no servidor) ou os conjuntos de validação/teste dos datasets rotulados, alimentando a fila de validação com a câmera `lote:<nome>`. Útil para infrações raras nos vídeos de campo.

---

## 4. Modelos de Visão Computacional e Contratos de Inferência

Parâmetros padrão definidos em [core/settings.py](vision-platform/services/inference-service/core/settings.py) e nas classes detectoras:

| Estágio | Arquivo / Classe | Modelo Esperado | Tensor de Entrada | Saída / Classes | Pós-processamento |
|---|---|---|---|---|---|
| Detecção Primária | [coco_detector.py](vision-platform/services/inference-service/infrastructure/detectors/coco_detector.py) (`COCODetector`) | `yolov8n.onnx` | `[1, 3, 640, 640]` (letterbox, pad `114`) | `[1, 84, 8400]` — 8 classes monitoradas (`0: person`, `1: bicycle`, `2: car`, `3: motorcycle`, `5: bus`, `7: truck`, `9: traffic light`, `11: stop sign`) | Threshold por classe (`0.40` pessoa/sinalização, `0.25` veículos) + NMS IoU `0.45` |
| Segmentação de Pista | [road_detector.py](vision-platform/services/inference-service/infrastructure/detectors/road_detector.py) (`RoadDetector`) | `road.onnx` (ou fallback morfológico HSV) | `[1, 3, 1024, 1024]` | Máscara binária da pista + `road_bbox` + `counting_line_roi` (`COUNTING_LINE_Y=0.7 ± 0.15`) | Fallback HSV (`S < 50`, `40 < V < 200`, morfologia `15×15`) quando modelo ausente |
| Capacete | [specialists.py](vision-platform/services/inference-service/infrastructure/detectors/specialists.py) / [helmet_live.py](vision-platform/services/inference-service/infrastructure/detectors/helmet_live.py) (`ONNXDetector`) | `helmet.onnx` (YOLO11s) | `[1, 3, 640, 640]` (BGR→RGB, letterbox, pad `114`) | `[1, 6, N]` — `0: BikesHelmets` (`motorcycle`), `1: BikesNoHelmets` (`helmet_violation`) | Limiar `0.40` + NMS agnóstico à classe + remapeamento do recorte para o quadro |
| Cinto de Segurança | [specialists.py](vision-platform/services/inference-service/infrastructure/detectors/specialists.py) / [seatbelt_worker.py](vision-platform/services/inference-service/workers/seatbelt_worker.py) (`ONNXDetector`, `allow_mock=False`) | `seatbelt.onnx` | `[1, 3, 640, 640]` (BGR→RGB, letterbox, pad `114`) | `[1, 6, 8400]` (`xywh` em pixels) — `0: person_without_seatbelt` (`seatbelt_violation`), `1: person_with_seatbelt` (`seatbelt_ok`) | Reversão de letterbox + NMS class-aware IoU `0.45` + remapeamento por `crop_bbox` e `orig_shape` |

---

## 5. Formulação Matemática (Radar Virtual e Indicadores de Tráfego)

### 5.1. Rastreamento e Radar Virtual ([api/live.py](vision-platform/services/inference-service/api/live.py))

- **Associação entre quadros (`CentroidTracker`):** utiliza matriz de distâncias euclidianas entre centróides ativos e novas detecções, com distância máxima de associação `max_distance = 90` pixels e expiração após `max_disappeared = 15` quadros sem correspondência.
- **Estimativa de velocidade:** dado o deslocamento em pixels $\Delta d_{\text{px}} = \sqrt{(x_t - x_{t-1})^2 + (y_t - y_{t-1})^2}$ entre os instantes $t_{t-1}$ e $t_t$ (com $\Delta t = \max(0{,}001,\, t_t - t_{t-1})$, utilizando o relógio do vídeo em arquivos gravados ou o relógio do sistema em fluxos ao vivo), a altura do quadro $H_{\text{frame}}$ e a calibração física equivalente à altura visível da cena $d_{\text{m}}$ (`dist_meters`):

  $$\Delta d_{\text{m}} = \Delta d_{\text{px}} \cdot \frac{d_{\text{m}}}{H_{\text{frame}}}, \qquad v_{\text{inst}} = 3{,}6 \cdot \frac{\Delta d_{\text{m}}}{\Delta t} \;\; [\text{km/h}]$$

- **Suavização Exponencial Adaptativa (EMA):** para atenuar oscilações de centróide causadas por variações de *bounding box*:

  $$v_t = \alpha \cdot v_{\text{inst}} + (1 - \alpha) \cdot v_{t-1}, \qquad \alpha = \begin{cases} 0{,}7 & \text{se } n \le 5 \text{ quadros rastreados} \\ 0{,}3 & \text{se } n > 5 \text{ quadros rastreados} \end{cases}$$

  Valores resultantes são limitados ao teto de $180{,}0\text{ km/h}$ para descarte de espúrios de associação. Veículos com $v_t > v_{\max}$ recebem a categoria `speed_violation`.
- **Linha virtual de contagem (orientação arbitrária):** a travessia de um objeto entre $Q_1 = (x_{t-1}, y_{t-1})$ e $Q_2 = (x_t, y_t)$ sobre o segmento de gatilho $P_1P_2$ é verificada pelo teste de interseção de segmentos via orientação anti-horária (CCW), contabilizando cada `track_id` uma única vez (`counted_ids`).

### 5.2. Indicadores Analíticos e Referências Nacionais ([api/stats.py](vision-platform/services/inference-service/api/stats.py) e [static/index.html](vision-platform/services/inference-service/static/index.html))

- **Estimativa de Emissão de $\text{CO}_2$:** aproximação baseada em fatores de referência da CETESB ($0{,}150\text{ kg/km}$ para veículos leves e $0{,}080\text{ kg/km}$ para motocicletas).
- **Headway Médio Estimado:** $h = \frac{3600}{q}$ (em segundos), onde $q$ é o volume contabilizado (`vehicle_counter`).
- **Comparativo com Benchmarks Nacionais Configurados:** conformidade no uso de capacete (referência SENATRAN: $94{,}5\%$), taxa de infração de velocidade (referência DNIT: $4{,}2\%$), uso de cinto de segurança (referência SENATRAN: $79{,}4\%$) e emissão média por veículo (referência: $145{,}0\text{ g/km}$).
- **Nível de Serviço (LOS A–F):** classificado na interface web em faixas operacionais com base no volume de veículos contabilizado (A até 500; B até 1.500; C até 3.000; D até 5.000; E até 8.000; F acima de 8.000).
- **Métricas de Radar:** velocidade média, mínima, máxima e percentil 95 (`p95_speed_kmh`), além da acurácia empírica obtida via validação humana (`is_correct`).

---

## 6. Persistência e Interface da API

### 6.1. Banco de Dados SQLite ([database.py](vision-platform/services/inference-service/infrastructure/database/database.py) e [models.py](vision-platform/services/inference-service/infrastructure/database/models.py))

As detecções são armazenadas na tabela `detections` (`id`, `timestamp`, `label`, `category`, `confidence`, `bbox` em JSON normalizado `[0, 1]`, `camera_id`, `source_model`, `frame_path`, `is_correct`, `track_id`, `speed_kmh`, a predição original `pred_label`/`pred_category`/`pred_bbox` e a autoria da validação `validated_by`/`validated_at`). O login usa `users` (hash scrypt da senha, papel, bloqueio), `auth_sessions` (só o SHA-256 do token) e `audit_log`. O banco fica fora do repositório (`~/.local/share/visiovia-dev/visiovia.db`, ignorado pelo `.gitignore`). Na inicialização, o SQLite é configurado com `journal_mode=WAL`, `synchronous=NORMAL`, `cache_size=-64000` (64 MB), `temp_store=MEMORY`, `mmap_size=268435456` (256 MB) e `busy_timeout=5000` (5 s).

### 6.2. Endpoints Expostos

| Grupo | Método | Rota | Descrição |
|---|---|---|---|
| Login | `GET` | `/login` | Tela de login, primeiro acesso (criar administrador) e troca de senha provisória |
| Login | `GET` | `/api/auth/status` | Se o login está ativo e se falta criar o primeiro administrador (público) |
| Login | `POST` | `/api/auth/setup` · `/api/auth/login` · `/api/auth/logout` | Primeiro administrador (só na máquina local), entrar e sair |
| Login | `GET`/`POST` | `/api/auth/me` · `/api/auth/password` | Usuário atual e troca da própria senha |
| Login (admin) | `GET`/`POST`/`PATCH` | `/api/auth/users[/{id}]` | Usuários: criar (senha provisória), papel, desativar, redefinir senha, desbloquear |
| Login (admin) | `GET` | `/api/auth/sessions` · `/api/auth/audit` | Sessões abertas e trilha de auditoria |
| Saúde | `GET` | `/health/live` | Sonda de disponibilidade do processo ASGI (`200`) |
| Saúde | `GET` | `/health/ready` | Verifica acesso ao SQLite e presença dos arquivos `MODEL_PATH` e `COCO_MODEL_PATH` (`200` ou `503`) |
| Painel | `GET` | `/` | Interface web principal ([static/index.html](vision-platform/services/inference-service/static/index.html)) |
| Métricas | `GET` | `/api/stats` | Consolidado de detecções, resumo por categoria, radar (`avg`/`min`/`max`/`p95`), acurácia TCC e benchmarks |
| Métricas | `GET` | `/api/timeline` | Série horária de detecções (`hours` entre 1 e 168) |
| Métricas | `GET` | `/api/timeline/speed` | Série horária de velocidade média e contagem (`hours` entre 1 e 168) |
| Métricas | `GET` | `/api/heatmap` | Matriz de ocorrência por dia da semana (0–6) e hora (0–23) |
| Métricas | `GET` | `/api/cameras/comparison` | Comparativo agregado por `camera_id` (detecções, infrações, confiança média e acurácia) |
| Métricas | `GET` | `/api/violations/speeders` | Top `N` registros ordenados por `speed_kmh` decrescente |
| Detecções | `GET` | `/api/detections` | Lista paginada/filtrada por `category` e `camera_id` |
| Detecções | `POST` | `/api/detections/{detection_id}/feedback` | Registra validação humana (`is_correct: bool`) |
| Detecções | `GET` | `/api/detections/review-queue` | Fila da validação rápida (somente pendentes, com filtro por categoria/câmera) |
| Detecções | `GET` | `/api/frames/{detection_id}` | Retorna o snapshot JPEG associado ao registro |
| Detecções | `POST` | `/api/detections/{detection_id}/testset` | Salva a imagem (original, sem anotações) e o rótulo YOLO num conjunto de teste por contexto |
| Detecções | `GET` | `/api/testsets` | Lista os conjuntos de teste por contexto e o número de imagens |
| Validação | `GET` | `/api/validation/models` | Precisão de campo por modelo/classe com IC 95% (Wilson) e métricas offline (`format=json\|csv`) |
| Validação | `GET` | `/api/validation/report` · `/api/validation/export` | Relatório científico (P/R/F1, Wilson, matrizes) e exportação com snapshot de reprodutibilidade |
| Validação | `GET`/`POST` | `/api/validation/ground-truth` | Gabarito manual por câmera/vídeo (revocação e MAE de contagem) |
| Sistema | `POST` | `/api/reset` | Remove registros do banco (global ou por `camera_id`); **só administrador** |
| Ao Vivo | `GET` | `/api/live/cameras` | Lista fontes configuradas (câmeras externas, vídeos em `VIDEOS_DIR` e demo sintético se habilitado) |
| Ao Vivo | `POST` | `/api/live/start` | Inicia thread de processamento ao vivo para `camera_id` (`realtime=true` pula quadros para tocar em tempo real) |
| Ao Vivo | `POST` | `/api/live/stop` | Interrompe a sessão ao vivo em andamento |
| Ao Vivo | `GET` | `/api/live/status` | Retorna FPS, quadros processados, resolução e estado da sessão |
| Ao Vivo | `GET` | `/api/live/stream` | Fluxo SSE com quadro anotado em JPEG Base64 e lista de detecções |
| Ao Vivo | `POST` | `/api/live/line` | Atualiza em tempo real as coordenadas normalizadas `(x1, y1, x2, y2)` da linha virtual |
| Ao Vivo | `POST` | `/api/live/speed` | Atualiza `max_speed` (km/h) e `dist_meters` (m) |
| Ao Vivo | `POST` | `/api/live/direction` | Define o sentido permitido de cada linha (travessias opostas geram contramão) |
| Ao Vivo | `GET`/`POST` | `/api/live/zones` | Zonas e linhas de regra por câmera, parâmetros e eventos da sessão |
| Ao Vivo | `GET` | `/api/live/line-events` | Eventos de travessia das linhas virtuais (sentido, `track_id`, contramão) |
| Upload | `POST` | `/api/upload/image` | Processa imagem avulsa com `COCODetector` (`full_pipeline` adiciona capacete e cinto; `only_specialists` grava só as infrações) |
| Upload | `POST` | `/api/upload/image/full` | Atalho para `/api/upload/image` com `full_pipeline=true` |
| Upload | `POST` | `/api/upload/video` | Inicia thread em background para processamento de vídeo (`frame_skip` 1–30) |
| Upload | `GET` | `/api/upload/status` | Consulta progresso do processamento de vídeo |
| Upload | `POST` | `/api/upload/video/cancel` | Cancela processamento de vídeo em andamento |
| Lote | `GET` | `/api/batch/presets` | Conjuntos rotulados disponíveis, com aviso quando o modelo em uso viu as imagens no treino |
| Lote | `POST` | `/api/batch/start` | Processa um conjunto (`preset`) ou uma pasta do servidor (`folder`) em background |
| Lote | `GET` | `/api/batch/status` | Progresso do lote (processadas, com detecção, detecções salvas, erros) |
| Lote | `POST` | `/api/batch/cancel` | Cancela o lote em andamento |

---

## 7. Execução e Testes

> **Login obrigatório.** No primeiro acesso a <http://127.0.0.1:8000>, a tela pede a criação do administrador.
> Papéis, segurança e recuperação de acesso estão em [`docs/AUTENTICACAO.md`](docs/AUTENTICACAO.md).
>
> **Segredos.** Nenhuma senha fica no repositório. As senhas dos usuários ficam só no banco local, como hash
> scrypt com sal (não são reversíveis). Credenciais de câmera (`RTSP_URL`) e demais configurações vão num `.env`
> local, que o `.gitignore` exclui; os modelos de configuração estão em `.env.example`.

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

Os testes localizam-se em [vision-platform/tests/](vision-platform/tests/):
- Unitários: [test_postprocessing.py](vision-platform/tests/unit/test_postprocessing.py), [test_tracker.py](vision-platform/tests/unit/test_tracker.py), [test_seatbelt_onnx.py](vision-platform/tests/unit/test_seatbelt_onnx.py), [test_primary_worker.py](vision-platform/tests/unit/test_primary_worker.py), [test_dashboard_mode.py](vision-platform/tests/unit/test_dashboard_mode.py) [test_recorded_video.py](vision-platform/tests/unit/test_recorded_video.py), [test_line_crossing.py](vision-platform/tests/unit/test_line_crossing.py), [test_helmet_live.py](vision-platform/tests/unit/test_helmet_live.py), [test_specialists.py](vision-platform/tests/unit/test_specialists.py), [test_model_metrics.py](vision-platform/tests/unit/test_model_metrics.py) e [test_batch_and_test_sets.py](vision-platform/tests/unit/test_batch_and_test_sets.py).
- Login, zonas e regras: [test_auth.py](vision-platform/tests/unit/test_auth.py), [test_zone_rules.py](vision-platform/tests/unit/test_zone_rules.py), [test_coco_postprocess.py](vision-platform/tests/unit/test_coco_postprocess.py) e [test_evaluation.py](vision-platform/tests/unit/test_evaluation.py).
- Integração: [test_api.py](vision-platform/tests/integration/test_api.py).

Execução a partir da raiz do repositório:

```bash
export PYTHONPATH="$PWD/vision-platform/services/inference-service"
export RTSP_URL="rtsp://test:test@localhost/stream"
python -m pytest -v vision-platform/tests/
```

---

## 8. Síntese dos Resultados Experimentais Registrados (`tcc_validation_results/`)

Os dados brutos armazenados em [tcc_validation_metrics.json](tcc_validation_results/tcc_validation_metrics.json) (gerados por [validate_tcc.py](vision-platform/ml/validate_tcc.py) em `05/10/2026` utilizando o gerador sintético `DemoDataGenerator` e o adaptador heurístico `ValidationDetectorAdapter`, sem modelos `.onnx` carregados) apresentam os seguintes resultados medidos:

| Experimento | Condição / Volume | Métricas Registradas |
|---|---|---|
| Validação em Imagens (sintéticas) | 10 imagens (`640×480`), `IoU >= 0,5` | `TP=30`, `FP=30`, `FN=0`; Precisão `50,0%`; Revocação `100,0%`; F1-Score `0,6667`; Acurácia `50,0%`; Latência média `3,6 ms` (`dp=1,09 ms`, `p95=5,1 ms`, `p99=5,68 ms`), `277,55 FPS` |
| Validação em Vídeo (`traffic_demo.mp4`) | 120 quadros (`640×480`), 720 detecções | Tempo total `0,83 s`; Latência média de inferência `3,07 ms` (`dp=0,95 ms`, `p95=4,47 ms`, `p99=5,21 ms`); Taxa de inferência `325,75 FPS`; Vazão completa com codificação MP4 `144,4 FPS` |
| Benchmark SQLite (modo WAL) | Inserção em lote de 2.000 registros | Tempo total `0,0254 s`; Vazão de escrita `78.697,96 reg/s` (`0,013 ms/reg`); Latência de consulta agregada `1,438 ms` |
| Benchmark API REST (`TestClient`) | 20 requisições por rota | `/health/live` (`200`, média `4,64 ms`); `/health/ready` (`503` por ausência de modelos ONNX, média `4,46 ms`); `/api/stats` (`200`, média `9,75 ms`); `/api/timeline?hours=24` (`200`, média `5,62 ms`); `/api/detections?limit=10` (`200`, média `8,65 ms`) |

> **Observação metodológica:** os 30 falsos positivos registrados na avaliação de imagens decorrem do adaptador heurístico por cor utilizado na ausência de pesos ONNX (que gera caixas espúrias na faixa central em 100% das amostras sintéticas), mantendo precisão em `50,0%` abaixo da meta de `85,0%` estipulada para modelos reais treinados. Os detalhes por imagem e por classe constam em [tcc_validation_report.md](tcc_validation_results/tcc_validation_report.md) e [tcc_validation_report.html](tcc_validation_results/tcc_validation_report.html).

---

## 9. Validação dos Modelos (Resultados do TCC)

### 9.1. Métricas offline (imagens rotuladas fora do treino)

| Modelo | Conjunto de teste | Precisão | Revocação | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Capacete (`helmet.onnx`, YOLO11s) | 181 fotos do teste limpo (sem cópias aumentadas do treino) — [lista](validacao/capacete_teste_limpo_181.txt) | 72,4% | 62,0% | 66,3% | 34,8% |
| Cinto (`seatbelt.onnx` v1.0.0, YOLOv8n) | 57 fotos nunca vistas pelo v1.0.0 — [lista](validacao/cinto_v1_ineditas_57.txt) | 76,5% | 65,0% | 73,2% | 37,8% |
| Veículos/motos/pessoas (`yolov8n.onnx`) | COCO val2017 (métrica oficial Ultralytics) | — | — | — | 37,3% |

### 9.2. Validação em campo (painel "Desempenho dos modelos")

A **Validação rápida** do dashboard (setas: → próxima, ← anterior, ↑ correto, ↓ incorreto) registra `is_correct` em cada detecção. O endpoint [`/api/validation/models`](vision-platform/services/inference-service/api/model_metrics.py) agrupa as respostas por modelo (COCO, capacete, cinto, contramão e regras de zona/lotação) e por classe, e calcula a precisão de campo $\hat p = \text{corretas} / \text{validadas}$ com o intervalo de confiança de 95% de Wilson:

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \qquad z = 1{,}96$$

Amostras com menos de 30 validações são sinalizadas como pequenas. A validação humana mede apenas a **precisão** (falsos positivos); a **revocação** e a acurácia de contagem vêm do gabarito por vídeo em [planilha_validacao.xlsx](validacao/planilha_validacao.xlsx) e das métricas offline.

### 9.3. Lotes de imagens e conjuntos de teste por contexto

- **Lotes (aba "Lote" do card de upload):** uma pasta do computador, um caminho no servidor ou um dos conjuntos dos datasets (`HELMET_DATASET_DIR`, `SEATBELT_DATASET_DIR`, `SEATBELT_CLEAN_DATASET_DIR`). Conjuntos que o modelo em uso viu no treino são exibidos com aviso de vazamento. Por padrão, gravam-se só as detecções de capacete e cinto.
- **Imagem original e gabarito:** ao lado de cada snapshot anotado (`<id>.jpg`) ficam a imagem limpa (`<id>_orig.jpg`) e, para imagens de dataset, o rótulo YOLO original (`<id>_gt.txt`).
- **Conjuntos de teste por contexto:** na validação rápida, o botão "Salvar no conjunto" (tecla **T**) copia a imagem para `models_local/test_sets/<contexto>/<modelo>/` no formato YOLO (`images/`, `labels/`, `data.yaml`, `meta.jsonl`). O rótulo é o gabarito do dataset ou a detecção validada (ou corrigida); detecções pendentes ou incorretas sem correção são recusadas. Para avaliar um contexto: `yolo val model=models_local/helmet.onnx data=models_local/test_sets/<contexto>/helmet/data.yaml`.

> **Privacidade:** `models_local/validation/` e `models_local/test_sets/` contêm imagens reais com pessoas e não são versionados.
