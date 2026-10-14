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

O **VisioVia Intelligence** é uma plataforma de monitoramento de tráfego em tempo real desenvolvida como Trabalho de Conclusão de Curso (TCC) em Ciência da Computação no **IFSULDEMINAS — Campus Muzambinho**. A plataforma combina visão computacional (YOLO), rastreamento de objetos (CentroidTracker), radar virtual de velocidade e validação humana para analisar automaticamente o comportamento de veículos e pedestres em vias e rodovias.

O sistema realiza inferências em tempo real a partir de câmeras de vídeo e fluxos RTSP, persistindo as detecções em SQLite e expondo uma interface web moderna (Dashboard Enterprise) e API REST.

---

## 🎯 Objetivos

- Apoiar a gestão institucional de tráfego com geração automática de insights e inferências em tempo real (Nível de Serviço, CO₂ emitido, anomalias).
- Estimar a velocidade de veículos por meio de **Radar Virtual** baseado em linhas de contagem e rastreamento visual.
- Coletar dados e métricas com **Validação Humana (TCC)** para calcular acurácia, precisão e revocação do modelo.
- Demonstrar viabilidade de uma solução de visão computacional de baixo custo e alta eficiência visual para banca acadêmica e uso real.

---

## 🚀 Funcionalidades Principalmente Atualizadas

| Categoria | Funcionalidades |
|---|---|
| **Detecção & YOLO** | Veículos (carros, caminhões, ônibus), motocicletas, pedestres e capacete |
| **Detecção de Vias** | Novo detector de vias/ruas (road_detector) para contextualização espacial |
| **Radar Virtual** | Estimativa de velocidade (km/h) via linha de contagem ajustável em tempo real |
| **Câmera ao Vivo** | Stream SSE (Server-Sent Events) com player em tempo real e overlay de métricas (FPS, resolução) |
| **Dashboard Enterprise** | Design Dark Mode profissional, gráficos temporais (Chart.js), alertas visuais e notificações Toast |
| **Inferência Analítica** | Cálculo do Nível de Serviço da via (LOS A-F), estimativa de CO₂ emitido (g/km) e anomalias de tráfego |
| **Modo Banca (TCC)** | Exibição algorítmica em tempo real da fórmula de velocidade e parâmetros para defesa acadêmica |
| **Validação Humana** | Interface de feedback (Correto/Incorreto) por detecção para cálculo de acurácia validada |
| **Sistema & API** | Endpoints REST para métricas, histórico de detecções, snapshots/frames salvos e reset de base |
| **Métricas de Velocidade** | Radar Virtual persistente: velocidade média/máxima/p95, veículos únicos por track_id, histograma de velocidade por hora |
| **Comparativo de Câmeras** | Tabela comparativa entre câmeras (detecções, infrações, acurácia, confiança média) |
| **Testes Automatizados** | Script `test_live.py` para validação de streams ao vivo e detecção de capacete |

---

## 🏗️ Arquitetura

O projeto é estruturado em camadas e microsserviços:

```
vision-platform/
├── services/
│   ├── inference-service/     # Serviço principal de inferência e API Web (ATIVO)
│   ├── alert-service/         # Serviço de alertas (planejado)
│   ├── analytics-service/     # Serviço de analytics (planejado)
│   ├── api-gateway/           # Gateway de API (planejado)
│   └── tracking-service/      # Serviço de rastreamento (planejado)
├── ml/                        # Datasets, notebooks e scripts de validação TCC
├── infra/                     # Configurações Docker e infraestrutura
├── shared/                    # Schemas Pydantic compartilhados
└── data/                      # Banco SQLite (visiovia.db) e frames salvos
```

### Pipeline de Inferência (inference-service)

O `inference-service` opera com processos paralelos via `multiprocessing` e servidor web FastAPI:

```
[Câmera RTSP / Vídeo / Live]
       │
       ▼
[capture_worker] ── frame_queue ──► [primary_worker (YOLOv8 COCO + Radar)]
                                        │
                     ┌──────────────────┴──────────────────┐
                     ▼                                     ▼
              [helmet_worker]                          detection_queue
              (detecção capacete)                            │
                     │                                       ▼
                     └───────────────────────────────► [persistence_worker]
                                                                │
                                                                ▼
                                                       [SQLite / visiovia.db]
```

#### Workers Atuais

- **capture_worker**: Captura frames de fontes RTSP, arquivos de vídeo ou webcam
- **primary_worker**: Detecção YOLOv8 (veículos, pedestres, motos) + Radar Virtual de velocidade
- **helmet_worker**: Detecção especializada de capacete em motociclistas
- **road_detector**: Detecção de vias/ruas para contextualização espacial (novo)
- **persistence_worker**: Persistência assíncrona de detecções no SQLite

---

## ⚙️ Como Executar

### Pré-requisitos

- Python 3.10+
- FFmpeg (opcional, para streams RTSP/vídeo)
- Dependências instaladas no ambiente virtual (`.venv`)

### Execução Rápida do Dashboard

Você pode iniciar o dashboard completo com o script utilitário:

```bash
./run_dashboard.sh
```

Acesse no seu navegador: **`http://localhost:8000`**

### Testes de Live Stream

Para testar streams ao vivo e detecção de capacete:

```bash
python test_live.py --source rtsp://your-camera-url
# ou
python test_live.py --source 0  # webcam local
```

---

## 🔌 Principais Endpoints da API

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` | `/` | Dashboard Web interativo |
| `GET` | `/api/stats` | Estatísticas consolidadas, categorias, acurácia TCC, resumo, radar_metrics (velocidade média/máxima/p95, veículos únicos) e validação por categoria |
| `GET` | `/api/timeline` | Histórico de detecções agrupadas por hora (últimas 24h) |
| `GET` | `/api/timeline/speed` | Histórico de velocidade média por hora (últimas 24h) |
| `GET` | `/api/detections` | Lista paginada de detecções com filtros por categoria |
| `POST` | `/api/detections/{id}/feedback` | Registra validação humana (correto/incorreto) para TCC |
| `GET` | `/api/frames/{id}` | Retorna a imagem do frame salvo da detecção |
| `GET` | `/api/violations/speeders` | Top N veículos mais rápidos registrados (speed_kmh, track_id, frame) |
| `GET` | `/api/cameras/comparison` | Comparativo de detecções, infrações e acurácia por câmera |
| `POST` | `/api/live/start` | Inicia o processamento ao vivo da câmera informada |
| `POST` | `/api/live/stop` | Interrompe o processamento ao vivo |
| `GET` | `/api/live/stream` | Endpoint SSE (Server-Sent Events) para transmissão do vídeo e métricas |
| `POST` | `/api/live/line` | Atualiza coordenadas da linha virtual de contagem e radar |
| `POST` | `/api/live/speed` | Atualiza parâmetros de velocidade (V-Máx e Distância da pista) |
| `POST` | `/api/reset` | Limpa todas as detecções do banco de dados para nova demonstração |

---

## 🏫 Contexto Acadêmico (TCC)

Desenvolvido como **Trabalho de Conclusão de Curso** em Ciência da Computação no **IFSULDEMINAS — Campus Muzambinho**.

O sistema foi desenhado para validação científica, contando com métricas quantitativas de acurácia via feedback humano, visualização pedagógica da fórmula de radar virtual no **Modo Banca**, e inferência de impacto de tráfego.

---

<div align="center">
  Desenvolvido com ❤️ para o IFSULDEMINAS — Campus Muzambinho
</div>