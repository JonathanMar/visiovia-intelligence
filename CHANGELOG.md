# Changelog

Mudanças relevantes por versão, no formato [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e com
[versionamento semântico](https://semver.org/lang/pt-BR/). O histórico completo está nos
[pull requests](https://github.com/JonathanMar/visiovia-intelligence/pulls?q=is%3Apr+is%3Amerged).

## [Não lançado]

### Adicionado

- `docs/tcc/`: monografia (PDF e DOCX), slides e roteiro da defesa, com o índice dos dados da pesquisa e dos
  repositórios de treino dos modelos.
- `validacao/campo/` e `scripts/exportar_validacao_campo.py`: conferência humana das cenas de campo, reconstruída
  do log de auditoria sem dados de quem validou.

- `validacao/campo/locais_campus.json` e `zonas.json`: locais das gravações e parâmetros das regras, como
  estavam na produção ao fim do TCC.

### Alterado

- Projeto arquivado após a defesa: atualizações automáticas de dependências (Dependabot) desligadas.
- `validacao/questionario/`: resultados agregados finais (n = 29; antes n = 15). O texto das questões abertas não
  é publicado, como prevê o termo de consentimento.

## [1.0.0] - 2026-12-14

Versão de fechamento do TCC (defesa em 14/12/2026).

### Adicionado

- **Modelos extras (plugins)**: qualquer detector YOLO em ONNX entra por `models_local/plugins.json`, sem mudar o
  código; roda em fotos, lotes e vídeos, aparece nos filtros, na fila de validação e nas métricas por modelo
  (`docs/NOVOS_MODELOS.md`). Novo `GET /api/models`.
- **Instalação em um comando** no Windows (`scripts/setup.ps1`, `start.ps1`), no Linux e no macOS
  (`scripts/setup.sh`, `start.sh`) e com Docker (`Dockerfile`, `docker-compose.yml`).
- `scripts/download_models.py`: baixa os modelos e confere o SHA-256 (`models_local/manifest.json`).
- **Configuração pelo terminal** (`scripts/configurar.sh` / `configurar.ps1`): administrador e usuários, senhas,
  opções do `.env`, modelos e situação da instalação; o setup abre a configuração inicial no fim.
- CI: testes no Linux e no Windows, instalação testada nos três sistemas e imagem Docker.
- Documentação: `docs/INSTALACAO.md`, `docs/NOVOS_MODELOS.md`, `docs/ARQUITETURA.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, `CITATION.cff`, modelos de issue e de pull request.
- `pyproject.toml` (pytest roda da raiz sem variáveis), `.editorconfig`, `.gitattributes`, `.python-version`.

### Mudado

- `.env.example` reescrito com as opções atuais (o antigo apontava para modelos e tamanhos que não existem mais).
- README reorganizado; a referência técnica foi para `docs/ARQUITETURA.md`.

### Removido

- Código legado sem uso: `app/` (rotas antigas), `find_camera.py`, `vision-platform/shared/`, `test_live.py`,
  `run_dashboard.sh`, arquivo vazio `vision-platform/bash`.
- Validação sintética antiga (`tcc_validation_results/`, `validate_tcc.py`, `vision-platform/ml/validation/`): usava
  imagens sintéticas e não era evidência (ver `docs/MODEL_CARD.md`). Continua no histórico do Git.
- `vision-platform/infra/docker/` (Compose com Postgres não usado e caminhos fixos de uma máquina) e o `Dockerfile`
  antigo do serviço: substituídos pelos da raiz.

## Até a 1.0.0

Desenvolvido de abril a dezembro de 2026 em 50+ pull requests. Marcos principais:

- Serviço de inferência FastAPI com YOLOv8n (COCO) em ONNX Runtime, rastreador e radar virtual.
- Especialistas de **capacete** (YOLO11s) e **cinto** (YOLOv8n) em recortes, com votação por objeto (#11).
- Avaliação científica: teste limpo sem cópias do treino, IC 95% de Wilson, gabarito por vídeo, ablação (#12, #26, #27).
- Login com papéis, sessões, bloqueio e auditoria; correções de auditoria de segurança (#12, #14, #18).
- Regras sem modelo novo: zonas e linhas (estacionamento, calçada, faixa, PARE, conversão, ciclofaixa, ônibus,
  cruzamento, linha contínua, sinal vermelho), moto com 3+ pessoas e animais (#23, #24, #38, #39).
- Celular ao volante experimental, em vídeo e em foto (#30, #51, #54).
- Modo ao vivo com câmeras públicas, stream direto e vários visitantes (#19, #31–#36).
- Mapa 3D do Campus Muzambinho com pontos de ocorrência e envio de vídeos com local (#20, #45, #47, #49, #57).
- Acesso de teste (`/demo`), página `/teste` e questionário à comunidade (#22, #29, #40, #42, #44, #48).
- Implantação contínua com systemd e proxy na Vercel (#13, #21); CI no GitHub Actions (#17).
- Modos Operação e Banca no painel (#15, #53, #56).

[Não lançado]: https://github.com/JonathanMar/visiovia-intelligence/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/JonathanMar/visiovia-intelligence/releases/tag/v1.0.0
