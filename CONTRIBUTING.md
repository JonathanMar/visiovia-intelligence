# Diretrizes de Contribuição — VisioVia Intelligence

Este documento descreve as convenções de desenvolvimento, versionamento e segurança adotadas no repositório do projeto VisioVia Intelligence (Trabalho de Conclusão de Curso — Bacharelado em Ciência da Computação, IFSULDEMINAS Campus Muzambinho).

---

## Pré-requisitos

- Python 3.10+
- Docker 24+ / Docker Compose v2+ ou Podman rootless
- FFmpeg instalado localmente (para fluxos RTSP)
- Arquivos de modelo ONNX configurados conforme `.env.example`

---

## Relato de Problemas

Ao registrar uma *issue*, inclua:
- Versão do Python e sistema operacional
- Logs relevantes de execução
- Passos para reprodução
- Comportamento esperado e comportamento observado

---

## Fluxo de Branches e Commits

```text
main                            <- branch estável
  └── feature/nome-da-feature   <- novas funcionalidades
  └── fix/nome-do-bug           <- correções
  └── chore/nome-da-tarefa      <- manutenção
```

Adota-se o padrão *Conventional Commits*:

```text
feat(escopo): descrição concisa
fix(escopo): descrição concisa
chore(escopo): descrição concisa
docs(escopo): descrição concisa
refactor(escopo): descrição concisa
test(escopo): descrição concisa
```

---

## Configuração de Desenvolvimento

```bash
cd vision-platform/services/inference-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
uvicorn main:app --reload
```

---

## Critérios para Pull Request e Segurança

- Executar a suíte de testes (`pytest`) e verificadores estáticos (`ruff`, `mypy`, `bandit`).
- Não versionar arquivos `.env`, credenciais, senhas, tokens ou chaves de API.
- Não versionar pesos de modelos (`.pt`, `.onnx`) nem ambientes virtuais (`.venv/`, `env/`).
- Não versionar imagens reais com pessoas (`models_local/validation/`, `models_local/test_sets/`, frames e vídeos de validação).
- Números apresentados como resultado devem vir de inferência real em imagens fora do treino; não usar mocks ou dados sintéticos como resultado.
- Atualizar a documentação técnica caso haja alteração de contrato ou comportamento.

---

## Licença

As contribuições submetidas a este repositório são licenciadas sob a [MIT License](./LICENSE).
