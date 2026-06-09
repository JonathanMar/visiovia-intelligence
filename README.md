# VisioVia Intelligence

<div align="center">

**Plataforma inteligente de monitoramento de tráfego baseada em visão computacional, deep learning e IoT**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-FF6F00?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-Acadêmico-blue?style=flat-square)](./LICENSE)

</div>

---

## 📋 Sobre o Projeto

O **VisioVia Intelligence** é uma plataforma de monitoramento de tráfego em tempo real desenvolvida como Trabalho de Conclusão de Curso (TCC) em Ciência da Computação no **IFSULDEMINAS — Campus Muzambinho**. A plataforma combina visão computacional, modelos de deep learning e infraestrutura baseada em microsserviços para analisar automaticamente o comportamento de veículos e pedestres em ambientes controlados como câmpus universitários.

O sistema realiza inferências em tempo real a partir de câmeras IP via RTSP, persistindo as detecções localmente via SQLite e expondo uma API REST para integração com dashboards e sistemas externos.

---

## 🎯 Objetivos

- Apoiar a gestão institucional de tráfego com geração automática de insights em tempo real
- Detectar comportamentos de risco de forma autônoma, sem intervenção humana contínua
- Produzir dados estruturados para embasar decisões de segurança e planejamento de infraestrutura
- Demonstrar viabilidade de uma solução de visão computacional de baixo custo em dispositivos de borda

---

## 🚀 Funcionalidades

| Categoria | Funcionalidades |
|---|---|
| **Detecção** | Veículos e pedestres; motociclistas; capacetes |
| **Comportamento** | Uso de celular ao volante; mãos fora do volante; ingestão de alimentos |
| **Motocicletas** | Monitoramento de capacete; manobras inseguras |
| **Tráfego** | Estacionamento irregular; pedestres em área de risco |
| **Sistema** | Alertas em tempo real; persistência de detecções; health checks |
| **API** | Upload de imagem para inferência; controle de câmera via RTSP; endpoints REST |

---

## 🏗️ Arquitetura

O projeto é estruturado como uma plataforma de microsserviços organizada em camadas:

```
vision-platform/
├── services/
│   ├── inference-service/     # Serviço principal de inferência (ATIVO)
│   ├── alert-service/         # Serviço de alertas (planejado)
│   ├── analytics-service/     # Serviço de analytics (planejado)
│   ├── api-gateway/           # Gateway de API (planejado)
│   └── tracking-service/      # Serviço de rastreamento (planejado)
├── ml/
│   ├── models/
│   │   └── helmet/weights/    # Pesos do modelo de detecção de capacete
│   ├── datasets/              # Datasets para treinamento
│   └── experiments/           # Experimentos e notebooks
├── edge/
│   ├── camera-agent/          # Agente de câmera (planejado)
│   └── edge-inference/        # Inferência na borda (planejado)
├── infra/
│   ├── docker/                # Docker Compose (dev e edge)
│   ├── kubernetes/            # Manifests Kubernetes (planejado)
│   └── terraform/             # IaC Terraform (planejado)
├── shared/                    # Schemas e utilitários compartilhados (pacote Python)
├── pipelines/                 # Pipelines de preprocessamento/pós-processamento
├── observability/             # Logging, métricas e tracing (planejado)
├── data/                      # Dados persistentes
├── tests/                     # Testes automatizados
└── deploy/                    # Scripts e configurações de deploy
```

### Pipeline de Inferência (inference-service)

O `inference-service` é o único serviço implementado. Ele opera com **4 processos paralelos** via `multiprocessing`:

```
[Câmera IP / RTSP]
       │
       ▼
[capture_worker]  ── frame_queue (maxsize=2) ─►  [primary_worker]
                                                      │ (YOLOv8n COCO)
                            ┌───────────────────────────────────────┤
                            │ (se moto detectada)   │ (todas detecções)
                            ▼                       ▼
                    [helmet_worker]         detection_queue
                    (modelo custom)                 │
                            │                       │
                            ▼                       ▼
                         detection_queue ───► [persistence_worker]
                                                     │
                                                     ▼
                                            [SQLite / visiovia.db]
```

---

## 🧠 Tecnologias

### Core
| Tecnologia | Uso |
|---|---|
| **Python 3.10+** | Linguagem principal |
| **FastAPI** | Framework REST API |
| **Uvicorn** | Servidor ASGI |
| **ONNX Runtime** | Inferência otimizada de modelos de ML (CPU) |
| **OpenCV (headless)** | Processamento de imagens e frames |
| **NumPy** | Computação numérica e manipulação de tensores |

### Infraestrutura
| Tecnologia | Uso |
|---|---|
| **FFmpeg** | Captura de stream RTSP em tempo real |
| **SQLAlchemy** | ORM e abstração de banco de dados |
| **SQLite (WAL mode)** | Persistência local de detecções |
| **Pydantic / pydantic-settings** | Validação de dados e configuração via `.env` |
| **structlog** | Logging estruturado em JSON |
| **Docker** | Containerização |
| **Docker Compose** | Orquestração local (dev e edge) |

### ML
| Tecnologia | Uso |
|---|---|
| **YOLOv8** | Arquitetura base de detecção de objetos |
| **ONNX** | Formato de modelo portável e otimizado |
| **INT8 Quantization** | Redução de tamanho e aumento de velocidade em edge |

---

## 📂 Estrutura do inference-service

```
inference-service/
├── main.py                    # Entrypoint: FastAPI + 4 processos paralelos
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── .env                       # Variáveis de ambiente (não commitado)
│
├── api/
│   ├── health.py              # /health/live e /health/ready (readiness real)
│   └── stats.py               # /api/stats, /api/timeline, /api/detections
│
├── core/
│   ├── settings.py            # Configurações via pydantic-settings
│   └── logging.py             # Setup de logging estruturado (structlog)
│
├── infrastructure/
│   ├── database/
│   │   ├── database.py        # Engine SQLAlchemy + WAL mode + migrate
│   │   └── models.py          # Modelo ORM: DetectionModel
│   ├── detectors/
│   │   ├── coco_detector.py   # Detector COCO: YOLOv8n ONNX
│   │   └── onnx_detector.py   # Detector genérico ONNX com type hints
│   ├── rtsp/
│   │   └── ffmpeg_stream.py   # Captura RTSP com timeout e stop() correto
│   └── storage/
│       └── frame_storage.py   # Persistência de frames JPEG
│
├── workers/
│   ├── capture_worker.py      # Processo 1: captura frames da câmera
│   ├── primary_worker.py      # Processo 2: YOLOv8n COCO (veículos, pessoas, motos)
│   ├── helmet_worker.py       # Processo 3: detector de capacete (frames com moto)
│   └── persistence_worker.py  # Processo 4: salva frames e detecções no SQLite
│
└── app/
    └── main.py                # Módulo legado — NÃO utilizado (stub documentado)
```

---

## ⚙️ Configuração

### Variáveis de Ambiente (`.env`)

| Variável | Padrão | Descrição |
|---|---|---|
| `RTSP_URL` | *(obrigatório)* | URL RTSP da câmera IP |
| `CAMERA_ID` | `camera-01` | Identificador da câmera |
| `MODEL_PATH` | `/models/yolov8n_int8.onnx` | Caminho para o modelo ONNX |
| `INPUT_WIDTH` | `416` | Largura de entrada do modelo |
| `INPUT_HEIGHT` | `416` | Altura de entrada do modelo |
| `CONFIDENCE_THRESHOLD` | `0.5` | Limiar de confiança para detecções |
| `TARGET_FPS` | `5` | FPS alvo para captura via FFmpeg |
| `FRAME_SKIP` | `2` | Frames a pular entre inferências |
| `MAX_QUEUE_SIZE` | `1` | Tamanho máximo da fila de frames |
| `SQLITE_PATH` | `/data/visiovia.db` | Caminho para o banco SQLite |
| `LOG_LEVEL` | `INFO` | Nível de log |
| `ENABLE_DEBUG` | `false` | Ativar modo debug |

Crie o arquivo `.env` a partir do template:

```bash
cd vision-platform/services/inference-service
cp .env.example .env
# Edite .env com suas credenciais RTSP e configurações
```

> **⚠️ Segurança:** O arquivo `.env` está no `.gitignore` e **nunca deve ser commitado**.

---

## 🐳 Como Executar

### Pré-requisitos

- Docker 24+
- Docker Compose v2+
- Um modelo ONNX exportado (ex: `yolov8n_int8.onnx`)
- Acesso a uma câmera IP com stream RTSP

### 1. Ambiente de Desenvolvimento (apenas banco de dados)

```bash
cd vision-platform/infra/docker
docker compose -f docker-compose.dev.yml up -d
```

Isso inicializa um container PostgreSQL para uso em ambiente de desenvolvimento.

### 2. Deploy no Edge (inference-service completo)

```bash
cd vision-platform/infra/docker

# Coloque o modelo ONNX em:
# vision-platform/infra/docker/models/yolov8n_int8.onnx

docker compose -f docker-compose.edge.yml up --build
```

O serviço ficará disponível em `http://localhost:8000`.

### 3. Execução local (sem Docker)

```bash
cd vision-platform/services/inference-service

# Criar e ativar ambiente virtual
python -m venv env
source env/bin/activate

# Instalar o pacote compartilhado
pip install -e ../../shared

# Instalar dependências do serviço
pip install -r requirements.txt

# Configurar variáveis de ambiente
cp .env.example .env  # edite com suas configurações

# Executar
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🔌 API Reference

### Health Checks

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` | `/health/live` | Liveness probe — verifica se o serviço está vivo |
| `GET` | `/health/ready` | Readiness probe — verifica se o serviço está pronto |

### Endpoints Ativos

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` | `/health/live` | Liveness probe — verifica se o processo está vivo |
| `GET` | `/health/ready` | Readiness probe — verifica banco de dados e modelos ONNX |
| `GET` | `/api/stats` | Métricas gerais para o dashboard |
| `GET` | `/api/timeline` | Detecções agrupadas por hora (param: `hours`, default 24) |
| `GET` | `/api/detections` | Últimas detecções com filtro por categoria |
| `GET` | `/api/frames/{id}` | Retorna frame JPEG de uma detecção |
| `GET` | `/` | Dashboard web (arquivo `static/index.html`) |

### Documentação Interativa

Com o serviço em execução, acesse:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

---

## 🗄️ Modelo de Dados

### Tabela `detections` (SQLite)

| Coluna | Tipo | Descrição |
|---|---|---|
| `id` | `UUID` (PK) | Identificador único da detecção |
| `timestamp` | `DateTime` | Data e hora da detecção (UTC) |
| `label` | `String` | Classe detectada (ex: `no_helmet`) |
| `confidence` | `Float` | Confiança do modelo (0.0 — 1.0) |
| `bbox` | `JSON` | Bounding box `[x1, y1, x2, y2]` |
| `camera_id` | `String` | Identificador da câmera de origem |

---

## 📦 Pacote Compartilhado (`shared`)

O módulo `shared` é um pacote Python instalável que expõe schemas Pydantic reutilizáveis entre serviços:

```python
from shared.schemas.prediction_response import PredictionResponse
from shared.schemas.detection import Detection
```

Para instalar em modo editável:
```bash
pip install -e vision-platform/shared
```

---

## ⚠️ Estado Atual e Limitações

> Este projeto está em desenvolvimento ativo. Os itens abaixo são limitações conhecidas:

1. **Classes do modelo** — O mapeamento de índice de classe para rótulo em `inference_worker.py` (`CLASS_NAMES`) deve ser ajustado para refletir as classes do modelo ONNX utilizado.
2. **`app/main.py` legado** — O módulo `app/main.py` contém rotas legadas que dependem de módulos (`app.services`, `app.repositories`, `app.infra`) ainda não migrados para a nova estrutura. Essas rotas existem para compatibilidade e não são parte do pipeline principal.
3. **Serviços planejados** — `alert-service`, `analytics-service`, `api-gateway` e `tracking-service` estão como scaffolds vazios (apenas `.gitkeep`), aguardando implementação.

---

## 🗺️ Roadmap

- [x] Serviço de inferência com pipeline multiprocessing
- [x] Captura de stream RTSP via FFmpeg
- [x] Detector ONNX com pré-processamento
- [x] Persistência em SQLite com WAL mode
- [x] API REST com FastAPI + health checks
- [x] Containerização com Docker e Docker Compose
- [ ] Integração completa do `persistence_worker` com os resultados reais
- [ ] Implementação do `alert-service` (notificações em tempo real)
- [ ] Implementação do `analytics-service` (dashboard e agregações)
- [ ] Implementação do `api-gateway`
- [ ] Implementação do `tracking-service` (rastreamento multi-objeto)
- [ ] Testes automatizados (unitários e de integração)
- [ ] Pipelines de preprocessamento e pós-processamento
- [ ] Configurações de observabilidade (métricas, tracing)
- [ ] Suporte a múltiplas câmeras simultâneas
- [ ] Exportação de modelos treinados para ONNX INT8

---

## 🏫 Contexto Acadêmico

Desenvolvido como **Trabalho de Conclusão de Curso** em Ciência da Computação no **IFSULDEMINAS — Campus Muzambinho**.

O projeto tem como objetivo demonstrar a viabilidade de uma solução completa de visão computacional aplicada à segurança de tráfego em ambientes institucionais, utilizando tecnologias de código aberto e hardware de baixo custo.

---

## ⚖️ Disclaimer

Este projeto é destinado a fins **acadêmicos e de pesquisa**. O uso em ambientes de produção requer revisão de segurança, adequação à LGPD (Lei Geral de Proteção de Dados) e conformidade com regulamentações locais de videomonitoramento.

---

<div align="center">
  Desenvolvido com ❤️ para o IFSULDEMINAS — Campus Muzambinho
</div>
