<div align="center">

# VisioVia Intelligence

**Detecção de condutas de risco no trânsito com câmeras comuns, em CPU, com conferência humana.**
Capacete, cinto, contramão, celular ao volante e regras de zona, com YOLO, ONNX Runtime e FastAPI.

<sub>Traffic risk-behaviour detection (no helmet, no seat belt, wrong-way driving, phone use) from ordinary cameras · YOLO + ONNX Runtime on CPU · FastAPI dashboard with human review. Docs in Brazilian Portuguese; <a href="#english-summary">English summary</a> below.</sub>

[![Testes](https://github.com/JonathanMar/visiovia-intelligence/actions/workflows/testes.yml/badge.svg)](https://github.com/JonathanMar/visiovia-intelligence/actions/workflows/testes.yml)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Plataformas](https://img.shields.io/badge/roda%20em-Windows%20%C2%B7%20Linux%20%C2%B7%20macOS%20%C2%B7%20Docker-informational.svg)](docs/INSTALACAO.md)

[Telas](#como-é) ·
[Instalação](docs/INSTALACAO.md) ·
[Acoplar um modelo novo](docs/NOVOS_MODELOS.md) ·
[Arquitetura](docs/ARQUITETURA.md) ·
[Contribuir](CONTRIBUTING.md)

<img src="docs/img/exemplo-deteccao.jpg" alt="Duas cenas encenadas no Campus Muzambinho com as caixas da plataforma: à esquerda, garupa sem capacete numa moto; à direita, motorista sem cinto num carro" width="100%">

<sub>Cenas <b>encenadas</b> no campus para testar a plataforma, com rostos e placas borrados. As caixas são as da própria plataforma.</sub>

</div>

---

## O que é

O **VisioVia** transforma imagens de câmeras comuns (câmera IP, celular, vídeo gravado) em **indicadores de segurança
viária**: com que frequência, onde e quando acontecem condutas de risco. Foi feito como Trabalho de Conclusão de Curso
em Ciência da Computação no **IFSULDEMINAS, Campus Muzambinho**, para o trânsito interno do campus.

O uso é **educativo**: o sistema aponta **suspeitas** e uma pessoa confere cada uma na fila de validação. Ele não
autua, não reconhece rostos e não lê placas.

| Grupo | O que detecta | Como |
|---|---|---|
| Equipamentos | sem capacete, sem cinto | modelos próprios (YOLO11s e YOLOv8n) no recorte de cada veículo, com votação |
| Circulação | contramão, velocidade estimada | linha virtual com sentido + rastreador; escala pelo tamanho do veículo |
| Celular | celular na mão do motorista (experimental) | recorte do para-brisa, lado do motorista e votação |
| Zonas e linhas desenhadas | estacionamento proibido, calçada, faixa de pedestres, PARE, conversão proibida, ciclofaixa, faixa e ponto de ônibus, cruzamento, linha contínua, sinal vermelho | geometria sobre o rastreador, sem modelo novo |
| Lotação | moto com 3 ou mais pessoas | pessoas associadas à moto, com votação |

E mais: painel web com login e papéis, modo ao vivo (câmeras IP e vídeos), envio de fotos e vídeos, processamento em
lote, mapa 3D do campus com os pontos de ocorrência, relatório científico com IC 95% de Wilson e página de teste pública.

## Como é

Capturas do sistema rodando localmente, com as imagens de exemplo que vêm no repositório
([créditos das fotos](vision-platform/services/inference-service/static/demo/CREDITOS.md)). A demonstração online
usada na defesa era temporária; para ver funcionando, [instale](#começar): leva poucos minutos e não precisa de placa
de vídeo.

<table>
<tr>
<td width="50%" valign="top">
<a href="docs/img/telas/teste-imagens.jpg"><img src="docs/img/telas/teste-imagens.jpg" alt="Página de teste: exemplos do campus à esquerda; à direita, a foto analisada com caixas (moto, ônibus e piloto sem capacete) e o resumo 'Infração encontrada: 1 sem capacete, análise em 0,3 s'"></a>
<b>Teste com imagens.</b> Escolha um exemplo ou envie uma foto: o sistema desenha as caixas e resume o que achou.
</td>
<td width="50%" valign="top">
<a href="docs/img/telas/fila-validacao.jpg"><img src="docs/img/telas/fila-validacao.jpg" alt="Fila de validação: imagem do carro com a caixa 'sem cinto', recorte ampliado, dados da detecção e campos para corrigir rótulo e categoria"></a>
<b>Fila de validação.</b> Cada suspeita é conferida por uma pessoa (correto, incorreto ou corrigido), com atalhos de teclado.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="docs/img/telas/infracoes-video.jpg"><img src="docs/img/telas/infracoes-video.jpg" alt="Seis quadros de câmera de cruzamento com as regras desenhadas: avanço do sinal vermelho, movimento proibido, PARE, linha contínua, ciclofaixa e estacionamento proibido, marcados como simulação"></a>
<b>Regras em vídeo.</b> Zonas e linhas desenhadas sobre a câmera viram infrações (aqui, regras simuladas para o exemplo).
</td>
<td width="50%" valign="top">
<a href="docs/img/telas/painel-registros.jpg"><img src="docs/img/telas/painel-registros.jpg" alt="Painel de operação: indicadores no topo, filtros por tipo de infração e tabela de detecções com categoria, confiança, câmera e botões de conferência"></a>
<b>Painel de operação.</b> Indicadores, filtros por infração e o registro de cada detecção, com a imagem a um clique.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="docs/img/telas/mapa-campus.jpg"><img src="docs/img/telas/mapa-campus.jpg" alt="Mapa 3D do Campus Muzambinho em imagem de satélite, inclinado, com os prédios em relevo"></a>
<b>Mapa 3D do campus.</b> Cada vídeo é marcado onde foi gravado, e o ponto passa a mostrar as infrações encontradas ali.
</td>
<td width="50%" valign="top">
<a href="docs/img/telas/modo-banca.jpg"><img src="docs/img/telas/modo-banca.jpg" alt="Modo banca: resumo do trabalho e principais infrações com os artigos do Código de Trânsito"></a>
<b>Modo banca.</b> Uma visão para apresentação: o trabalho, as infrações com os artigos do CTB e, abaixo, os resultados.
</td>
</tr>
</table>

## Resultados (TCC)

| Avaliação | Resultado |
|---|---|
| Capacete, 181 fotos inéditas (sem cópias do treino) | mAP@50 66,3% (84,2% na classe "sem capacete") |
| Cinto, 47 fotos inéditas (sem cópias do treino) | mAP@50 73,5% (80,9% na classe "sem cinto") |
| Campo: alertas de capacete conferidos | **94 de 97 corretos (96,9%; IC 95% 91,3–98,9%)** |
| Campo: detector geral (veículos, motos, pessoas) | 511 de 513 corretos (99,6%) |
| Campo: cinto com câmera ao nível da rua | 0 de 3: o modelo exige câmera elevada (resultado negativo, documentado) |
| Questionário à comunidade (n = 29) | 96,6% acham os indicadores úteis; 86,2% apoiariam o uso sem identificação |

As cenas de campo foram **encenadas** (27 trechos em 4 locais): medem se a plataforma acerta, não a frequência real
de infrações no campus. Métodos, limitações e licenças: [MODEL_CARD.md](docs/MODEL_CARD.md) e
[PROTOCOLO_AVALIACAO_TCC.md](docs/PROTOCOLO_AVALIACAO_TCC.md). A monografia, os slides da defesa e os dados que
sustentam cada número estão em [docs/tcc/](docs/tcc/).

## Começar

Precisa do **Python 3.12** (funciona do 3.10 ao 3.12; o 3.13 ou mais novo ainda não) e do Git. Não precisa de placa de vídeo.

**Windows** (PowerShell):

```powershell
git clone https://github.com/JonathanMar/visiovia-intelligence.git
cd visiovia-intelligence
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\scripts\setup.ps1
.\start.ps1
```

**Linux / macOS**:

```bash
git clone https://github.com/JonathanMar/visiovia-intelligence.git
cd visiovia-intelligence
./scripts/setup.sh
./start.sh
```

**Docker** (qualquer sistema):

```bash
python3 scripts/download_models.py    # Windows: py scripts\download_models.py
docker compose up --build -d
docker compose exec visiovia python /opt/visiovia/scripts/configurar.py primeira-vez
```

O script de instalação cria o ambiente virtual, instala as dependências, gera o `.env`, baixa os modelos com
conferência do SHA-256 e, no fim, **pergunta pelo terminal** o usuário e a senha do administrador e as opções
principais. Depois é só abrir <http://127.0.0.1:8000>.

Para mudar a configuração depois (usuários, senhas, opções, modelos, situação da instalação):

```bash
./scripts/configurar.sh                 # Windows: .\scripts\configurar.ps1
./scripts/configurar.sh status          # o que está pronto e o que falta
./scripts/configurar.sh set DEMO_ENABLED=false
```

Detalhes, GPU, configuração e problemas comuns: **[docs/INSTALACAO.md](docs/INSTALACAO.md)**.

## Acoplar um modelo novo

Um detector YOLO exportado em ONNX entra **sem mudar o código**: basta copiar o `.onnx` para `models_local/` e
descrevê-lo em `models_local/plugins.json`. Ele passa a rodar nas fotos, nos lotes e nos vídeos, aparece nos filtros e
na fila de validação e ganha métricas próprias.

```json
{ "models": [ { "name": "placas", "title": "Placas de trânsito", "file": "placas_transito.onnx",
    "classes": [ { "label": "R-1", "category": "traffic_sign_stop", "display": "Placa PARE (R-1)" } ] } ] }
```

Passo a passo, regras que usam o modelo novo e o ponto de extensão do modo ao vivo:
**[docs/NOVOS_MODELOS.md](docs/NOVOS_MODELOS.md)**.

## Como funciona

```mermaid
flowchart LR
    A[Câmera IP / vídeo / foto] --> B[Detector geral<br/>YOLOv8n COCO]
    B --> C[Rastreador]
    C --> D[Linhas e zonas<br/>contramão, PARE, calçada...]
    B --> E[Recortes de motos e carros]
    E --> F[Especialistas<br/>capacete · cinto · celular]
    B --> P[Modelos extras<br/>plugins.json]
    D --> V[Votação: um alerta por objeto]
    F --> V
    P --> V
    V --> Q[Fila de conferência humana]
    Q --> I[Indicadores, mapa e relatório]
```

Tudo roda num único serviço FastAPI ([`inference-service`](vision-platform/services/inference-service/)) com
ONNX Runtime em CPU e banco SQLite. Referência completa (contratos dos modelos, fórmulas, API e validação):
[docs/ARQUITETURA.md](docs/ARQUITETURA.md).

## Documentação

| Documento | Conteúdo |
|---|---|
| [INSTALACAO.md](docs/INSTALACAO.md) | Windows, Linux, macOS e Docker; modelos; `.env`; GPU; problemas comuns |
| [NOVOS_MODELOS.md](docs/NOVOS_MODELOS.md) | Acoplar um detector novo (ex.: placas de trânsito) sem mudar o código |
| [ARQUITETURA.md](docs/ARQUITETURA.md) | Estrutura, fluxos, contratos dos modelos, fórmulas, banco e API |
| [MODEL_CARD.md](docs/MODEL_CARD.md) | Ficha dos modelos, métricas, uso pretendido e licenças |
| [PROTOCOLO_AVALIACAO_TCC.md](docs/PROTOCOLO_AVALIACAO_TCC.md) | Protocolo de avaliação e definições dos eventos |
| [JUSTIFICATIVA_TREINO_E_VALIDACAO.md](docs/JUSTIFICATIVA_TREINO_E_VALIDACAO.md) | Por que o treino e a validação foram feitos assim |
| [NOVAS_INFRACOES_TCC.md](docs/NOVAS_INFRACOES_TCC.md) | Infrações escolhidas, descartadas e desempenho |
| [CELULAR_AO_VOLANTE.md](docs/CELULAR_AO_VOLANTE.md) | Celular ao volante: desenho, sondagem e limitações |
| [MAPA_CAMPUS.md](docs/MAPA_CAMPUS.md) | Mapa 3D do campus e pontos de ocorrência |
| [AUTENTICACAO.md](docs/AUTENTICACAO.md) | Login, papéis, sessões e recuperação de acesso |
| [RESULTADO_IMPLEMENTACAO_TCC.md](docs/RESULTADO_IMPLEMENTACAO_TCC.md) | Relatório científico e ablação |
| [tcc/](docs/tcc/) | Monografia, slides da defesa e dados da pesquisa |
| [questionario/](docs/questionario/) | Questionário de percepção: instrumento e análise |
| [CHANGELOG.md](CHANGELOG.md) | O que entrou em cada versão |

## Projetos relacionados

Os modelos treinados no TCC têm o código de treino, os conjuntos e os testes em repositórios próprios:

- [helmet-detect](https://github.com/JonathanMar/helmet-detect): treino e teste limpo do modelo de capacete (YOLO11s).
- [seatbelt-training](https://github.com/JonathanMar/seatbelt-training): treino do modelo de cinto (YOLOv8n).

## Contribuir

Contribuições são bem-vindas: correções, novos modelos, novas regras, traduções. Leia o
[CONTRIBUTING.md](CONTRIBUTING.md) (ambiente, testes, padrão de commits) e o
[Código de Conduta](CODE_OF_CONDUCT.md). Vulnerabilidades: [SECURITY.md](SECURITY.md).

## Como citar

Se este trabalho ajudou a sua pesquisa, cite-o (o GitHub gera o formato em "Cite this repository", a partir do
[CITATION.cff](CITATION.cff)):

> MARCON, Jonathan de Oliveira. **VisioVia Intelligence: detecção automática de condutas de risco no trânsito
> interno do campus com câmeras comuns**. 2026. Trabalho de Conclusão de Curso (Bacharelado em Ciência da
> Computação), Instituto Federal do Sul de Minas Gerais, Campus Muzambinho, 2026.

## Licença

Código sob a [licença MIT](LICENSE). Os **pesos dos modelos** foram treinados ou exportados com a biblioteca
Ultralytics e seguem a **AGPL-3.0**; as imagens de exemplo têm os créditos em
[`static/demo/CREDITOS.md`](vision-platform/services/inference-service/static/demo/CREDITOS.md). Detalhes em
[MODEL_CARD.md, seção 6](docs/MODEL_CARD.md#6-licenças-ponto-a-declarar-no-tcc).

Orientador: Prof. Paulo César dos Santos. IFSULDEMINAS, Campus Muzambinho.

---

<a id="english-summary"></a>
<details>
<summary><b>English summary</b></summary>

**VisioVia Intelligence** is an open-source road-safety analytics platform that detects risky traffic behaviour from
ordinary cameras, on CPU only: riders without a **helmet**, occupants without a **seatbelt**, **wrong-way** driving,
**phone use while driving** (experimental) and rule-based zone violations (illegal parking, sidewalk, stop sign,
crosswalk, bus lane, red light…). It uses YOLO detectors exported to **ONNX Runtime**, a centroid tracker, virtual
lines and per-object voting, served by **FastAPI** with a web dashboard, login, live mode, photo/video upload and a
human review queue with Wilson confidence intervals. New YOLO/ONNX detectors (e.g. traffic signs) can be plugged in
through a JSON file without code changes ([docs/NOVOS_MODELOS.md](docs/NOVOS_MODELOS.md)).

Built as an undergraduate thesis (Computer Science, IFSULDEMINAS, Brazil). Quick start: `./scripts/setup.sh && ./start.sh`
(Linux/macOS), `.\scripts\setup.ps1; .\start.ps1` (Windows) or `docker compose up --build`. Documentation is in
Brazilian Portuguese.

</details>
