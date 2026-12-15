# Como contribuir

Obrigado pelo interesse! O VisioVia começou como TCC e está aberto para continuar: correções, novos modelos (por
exemplo, placas de trânsito), novas regras, melhorias no painel, documentação e traduções.

Ao participar, você concorda com o [Código de Conduta](CODE_OF_CONDUCT.md).

## Por onde começar

- **Achou um erro?** Abra uma [issue de bug](https://github.com/JonathanMar/visiovia-intelligence/issues/new/choose)
  com os passos para reproduzir, o sistema operacional, a versão do Python e o log.
- **Quer acoplar um modelo?** Leia [docs/NOVOS_MODELOS.md](docs/NOVOS_MODELOS.md) e abra uma issue "Novo modelo".
- **Ideia de funcionalidade?** Abra uma issue antes de começar algo grande, para combinar o caminho.
- **Vulnerabilidade?** Não abra issue pública: siga o [SECURITY.md](SECURITY.md).

## Ambiente de desenvolvimento

```bash
git clone https://github.com/JonathanMar/visiovia-intelligence.git
cd visiovia-intelligence
./scripts/setup.sh --dev          # Windows: .\scripts\setup.ps1 -Dev
./start.sh --reload               # Windows: .\start.ps1 -Reload
```

O `--dev` instala pytest, ruff, mypy, bandit e os hooks do pre-commit. Detalhes por sistema em
[docs/INSTALACAO.md](docs/INSTALACAO.md). O editor pega o estilo do [`.editorconfig`](.editorconfig).

### Onde fica cada coisa

| Pasta | O que tem |
|---|---|
| `vision-platform/services/inference-service/api/` | rotas FastAPI |
| `.../domain/` | regras puras (linhas, zonas, celular, avaliação): o lugar de regras novas, testáveis sem modelo |
| `.../infrastructure/detectors/` | detectores ONNX, especialistas e modelos extras (`plugins.py`) |
| `.../static/` | painel, login e página de teste (HTML + JS sem build) |
| `vision-platform/tests/` | testes unitários e de integração |
| `scripts/` | instalação, modelos, usuários e análises do TCC |
| `docs/` | documentação |

Mapa completo em [docs/ARQUITETURA.md](docs/ARQUITETURA.md).

## Testes

```bash
.venv/bin/python -m pytest                 # Windows: .venv\Scripts\python.exe -m pytest
.venv/bin/python -m pytest -k plugins      # só um grupo
```

Toda mudança de comportamento vem com teste. Os testes não usam câmera nem modelos reais: use detectores falsos (veja
`FakeONNX` em `test_specialists.py` e `FakeYOLO` em `test_plugins.py`). A CI roda os testes no Linux e no Windows,
testa a instalação nos três sistemas e constrói a imagem Docker; o pull request só entra com tudo verde.

Qualidade (opcional, recomendado):

```bash
.venv/bin/pre-commit run --all-files       # Windows: .venv\Scripts\pre-commit.exe run --all-files
```

## Branches e commits

- Parta da `main` atualizada e crie uma branch: `feat/...`, `fix/...`, `docs/...`, `chore/...`.
- Mensagens no padrão [Conventional Commits](https://www.conventionalcommits.org/pt-br/), em português:

  ```text
  feat(modelos): detector de placas como modelo extra
  fix(ao-vivo): stream travava ao trocar de câmera
  docs(instalacao): passo do FFmpeg no Windows
  ```

- Um pull request por assunto, com a descrição do que muda, como testar e prints quando mexer no painel.

## Regras do projeto

- **Nada de segredos no Git**: `.env`, senhas, tokens, URLs de câmera com usuário e senha.
- **Nada de pesos de modelo no Git** (`.pt`, `.onnx`): publique numa *release* e registre em
  `models_local/manifest.json` com o SHA-256.
- **Nada de imagens reais de pessoas** fora das já publicadas com rosto e placa borrados (`models_local/validation/`,
  `models_local/test_sets/`, frames e vídeos de validação ficam fora do repositório).
- **Resultado é medido, não simulado**: números apresentados como resultado vêm de inferência real em imagens fora do
  treino, com o tamanho da amostra; nunca de mocks ou dados sintéticos.
- **O sistema aponta, uma pessoa confere**: nada de autuação automática, reconhecimento facial ou leitura de placas.
- Documentação atualizada junto com mudanças de comportamento, de configuração ou da API.

## Licença das contribuições

Contribuições entram sob a [licença MIT](LICENSE) do código. Modelos treinados com Ultralytics seguem a AGPL-3.0
([MODEL_CARD.md](docs/MODEL_CARD.md), seção 6).
