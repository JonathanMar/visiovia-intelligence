# Instalação e configuração

Três caminhos, do mais simples ao mais flexível. Todos sobem o painel em <http://127.0.0.1:8000>.

| Caminho | Para quem | Precisa de |
|---|---|---|
| [Script de instalação](#1-script-de-instalação-recomendado) | quem vai usar ou desenvolver | Python 3.12 (3.10 a 3.12) e Git |
| [Docker](#2-docker) | quem só quer rodar, sem instalar Python | Docker Desktop (Windows/macOS) ou Docker Engine (Linux) |
| [Manual](#3-instalação-manual) | quem quer controlar cada passo | Python 3.10 a 3.12 |

Requisitos de máquina: processador x86-64 (ou ARM64 no Linux e no macOS) com 4 núcleos e 8 GB de RAM é o confortável. **Não precisa de
placa de vídeo**: tudo roda em CPU com ONNX Runtime. Espaço: ~1 GB (dependências) + ~100 MB (modelos).

---

## 1. Script de instalação (recomendado)

O script cria o ambiente virtual `.venv`, instala as dependências, cria o `.env` a partir do `.env.example`, baixa
os modelos (com conferência do SHA-256) e, no fim, abre a **configuração inicial no terminal**: cria o administrador
(usuário e senha) e pergunta as opções principais (cadastro aberto, `/demo`, pasta de vídeos, CPU ou GPU...).
Tudo pode ser mudado depois com o [assistente de configuração](#configuração-pelo-terminal).

### Windows 10/11

1. Instale o **Python 3.12** em <https://www.python.org/downloads/> e marque **"Add python.exe to PATH"**
   (ou, no terminal: `winget install Python.Python.3.12`).
2. Instale o **Git**: <https://git-scm.com/download/win> (ou `winget install Git.Git`).
3. No **PowerShell**:

   ```powershell
   git clone https://github.com/JonathanMar/visiovia-intelligence.git
   cd visiovia-intelligence
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force   # libera scripts só nesta janela
   .\scripts\setup.ps1
   .\start.ps1
   ```

4. Abra <http://127.0.0.1:8000> e entre com o administrador criado no passo 3.

Opções: `.\scripts\setup.ps1 -Dev` (ferramentas de teste e qualidade), `-NoModels` (não baixa os modelos),
`-NoConfig` (não abre a configuração inicial);
`.\start.ps1 -Port 8080`, `-BindHost 0.0.0.0` (aceita outras máquinas da rede), `-Reload` (desenvolvimento).
Os dados ficam em `%LOCALAPPDATA%\VisioVia\` (troque com `$env:VISIOVIA_DATA_DIR`).

> **WSL**: também funciona. Dentro do Ubuntu do WSL, siga as instruções do Linux.

### Linux (Ubuntu, Debian, Fedora, Arch…)

```bash
# Ubuntu/Debian: sudo apt install -y git python3 python3-venv
# Fedora:        sudo dnf install -y git python3
git clone https://github.com/JonathanMar/visiovia-intelligence.git
cd visiovia-intelligence
./scripts/setup.sh
./start.sh
```

Opções: `./scripts/setup.sh --dev`, `--no-models`, `--no-config`; `./start.sh --port 8080`, `--host 0.0.0.0`, `--reload`.
Para parar: `Ctrl+C` ou `./stop.sh`. Os dados ficam em `~/.local/share/visiovia-dev/` (troque com
`VISIOVIA_DATA_DIR=/outro/lugar ./start.sh`).

### macOS (Intel ou Apple Silicon)

```bash
brew install python@3.12 git        # ou o instalador de python.org
git clone https://github.com/JonathanMar/visiovia-intelligence.git
cd visiovia-intelligence
./scripts/setup.sh
./start.sh
```

---

## 2. Docker

Funciona igual no Windows, no macOS e no Linux.

```bash
git clone https://github.com/JonathanMar/visiovia-intelligence.git
cd visiovia-intelligence
python3 scripts/download_models.py       # baixa os modelos para ./models_local (uma vez; Windows: py scripts\download_models.py)
docker compose up --build -d
docker compose exec visiovia python /opt/visiovia/scripts/configurar.py primeira-vez   # cria o administrador
```

Abra <http://127.0.0.1:8000> e entre com o usuário criado. O primeiro administrador **precisa** ser criado pelo
comando acima: por segurança, o painel só cria o primeiro administrador para acessos da própria máquina, e dentro do
contêiner o navegador não conta como local.

- Banco e imagens ficam no volume `visiovia-data` (sobrevive a `docker compose down`; apague com `down -v`).
- Configuração: o `vision-platform/services/inference-service/.env` é lido se existir (copie do `.env.example`).
- Vídeos gravados para o modo ao vivo: descomente a linha `videos_local` em `docker-compose.yml`.
- Para aceitar acessos de outras máquinas, troque `127.0.0.1:8000:8000` por `8000:8000` (e use HTTPS na frente).

---

## 3. Instalação manual

Linux e macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r vision-platform/services/inference-service/requirements.txt
cp vision-platform/services/inference-service/.env.example vision-platform/services/inference-service/.env
.venv/bin/python scripts/download_models.py
cd vision-platform/services/inference-service
../../../.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r vision-platform\services\inference-service\requirements.txt
copy vision-platform\services\inference-service\.env.example vision-platform\services\inference-service\.env
.venv\Scripts\python.exe scripts\download_models.py
cd vision-platform\services\inference-service
..\..\..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Iniciado assim (sem `start.sh`/`start.ps1`), o serviço usa os valores do `.env`; defina `SQLITE_PATH` e `FRAMES_DIR`
lá com caminhos absolutos que existam. Os comandos de usuário ([seção 5](#5-configuração-env)) precisam do mesmo banco: rode-os com
`SQLITE_PATH=/caminho/visiovia.db` (no PowerShell: `$env:SQLITE_PATH="C:\caminho\visiovia.db"`).

---

## 4. Modelos

`scripts/download_models.py` baixa os modelos listados em [`models_local/manifest.json`](../models_local/manifest.json)
da página de *releases* do projeto e confere o SHA-256 de cada um:

```bash
.venv/bin/python scripts/download_models.py             # todos (Windows: .venv\Scripts\python.exe)
.venv/bin/python scripts/download_models.py --required  # só os obrigatórios
.venv/bin/python scripts/download_models.py --check     # só confere o que já está na pasta
```

Sem os obrigatórios (`yolov8n.onnx`, `helmet.onnx`, `seatbelt.onnx`) o painel abre, mas `/health/ready` responde 503
e as detecções ficam desligadas. O `phone_yolo11s_1280.onnx` é opcional (celular ao volante em vídeos, experimental).
Para usar outro arquivo, aponte as variáveis `COCO_MODEL_PATH`, `MODEL_PATH`, `SEATBELT_MODEL_PATH` e
`VIDEO_PHONE_MODEL_PATH` no `.env`. Para acoplar um modelo **novo**, veja [NOVOS_MODELOS.md](NOVOS_MODELOS.md).

### GPU (opcional)

O padrão é CPU. Com placa NVIDIA e CUDA instalados, troque o pacote do ONNX Runtime no ambiente virtual:

```bash
pip uninstall -y onnxruntime && pip install onnxruntime-gpu==1.18.0
```

e deixe `INFERENCE_DEVICE=auto` (ou `cuda`) no `.env`.

---

## 5. Configuração (`.env`)

Todas as opções estão comentadas em
[`vision-platform/services/inference-service/.env.example`](../vision-platform/services/inference-service/.env.example);
a lista completa com os valores padrão fica em
[`core/settings.py`](../vision-platform/services/inference-service/core/settings.py). As mais usadas:

| Variável | Padrão | Para que serve |
|---|---|---|
| `RTSP_URL` | `disabled://no-camera` | Câmera IP para o pipeline em segundo plano (`./start.sh --mode full --rtsp rtsp://...`) |
| `ENABLE_BACKGROUND_PIPELINE` | `false` | Liga os processos de captura RTSP (precisa de FFmpeg) |
| `SQLITE_PATH` / `FRAMES_DIR` | pasta de dados do sistema | Banco e imagens das detecções |
| `VIDEOS_DIR` | `videos_local/` | Vídeos que aparecem como câmeras no modo ao vivo |
| `PLUGINS_PATH` | `models_local/plugins.json` | Modelos extras ([NOVOS_MODELOS.md](NOVOS_MODELOS.md)) |
| `INFERENCE_DEVICE` | `auto` | `cpu`, `cuda` ou automático |
| `AUTH_SIGNUP_ENABLED` / `DEMO_ENABLED` | `true` | Cadastro aberto e link `/demo` (papel visitante) |
| `SURVEY_URL` | vazio | Link de questionário mostrado na página `/teste` |

Login, papéis e recuperação de acesso: [AUTENTICACAO.md](AUTENTICACAO.md).

### Configuração pelo terminal

O assistente faz pelo terminal tudo o que a instalação precisa, sem editar arquivos à mão (no Docker, a parte de
usuários e a conferência; as opções ficam no `.env` do computador):

```bash
./scripts/configurar.sh                  # menu: situação, usuários, opções, modelos
./scripts/configurar.sh status           # o que está pronto e o que falta (sai com 1 se faltar algo)
./scripts/configurar.sh primeira-vez     # administrador + opções principais (o setup já chama)
./scripts/configurar.sh usuarios         # criar, listar, redefinir senha, desbloquear, desativar
./scripts/configurar.sh opcoes           # perguntas sobre as opções principais do .env
./scripts/configurar.sh set DEMO_ENABLED=false AUTH_SIGNUP_ENABLED=false   # sem perguntas (scripts)
./scripts/configurar.sh modelos          # confere e baixa os modelos
```

No Windows, os mesmos comandos com `.\scripts\configurar.ps1` (ex.: `.\scripts\configurar.ps1 usuarios`); numa janela
nova do PowerShell, rode antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force`. Valores com vírgula
vão entre aspas: `.\scripts\configurar.ps1 set "AUTH_ALLOWED_ORIGINS=https://a.exemplo,https://b.exemplo"`. No Docker:
`docker compose exec visiovia python /opt/visiovia/scripts/configurar.py usuarios`; lá as opções ficam no `.env` do
computador (o Compose lê) e valem depois de `docker compose up -d`.

As senhas são pedidas sem aparecer na tela e gravadas só como hash no banco; o `.env` não guarda senha de usuário.
As opções valem no próximo início do serviço (Ctrl+C e `./start.sh` de novo). O `set` confere o valor antes de
gravar, recusa opções que não existem e pede segredos (como `PROXY_SECRET`) sem mostrar na tela: `set PROXY_SECRET`. Para comandos avulsos de usuário também existe
`scripts/gerenciar_usuarios.py` (`listar`, `criar`, `redefinir-senha`, `desbloquear`, `ativar`, `desativar`).

---

## 6. Testes

```bash
./scripts/setup.sh --dev            # Windows: .\scripts\setup.ps1 -Dev
.venv/bin/python -m pytest          # Windows: .venv\Scripts\python.exe -m pytest
```

A configuração do pytest está no `pyproject.toml`: o comando roda da raiz do repositório, sem variáveis de ambiente.
A CI roda os mesmos testes no Linux e no Windows, testa a instalação no Linux, no Windows e no macOS e constrói a
imagem Docker ([.github/workflows/testes.yml](../.github/workflows/testes.yml)).

---

## 7. Produção

- **Servidor Linux com systemd** (implantação contínua a cada push na `main`): [deploy/local-cd/README.md](../deploy/local-cd/README.md).
- **Domínio público com HTTPS** pela Vercel, como proxy até o servidor: [deploy/vercel/README.md](../deploy/vercel/README.md).
- Em rede, ponha HTTPS na frente (proxy reverso) e defina `AUTH_ALLOWED_ORIGINS` com o domínio do proxy.

---

## 8. Problemas comuns

| Sintoma | Causa provável | Solução |
|---|---|---|
| `setup.ps1` / `configurar.ps1` / `start.ps1` não pode ser carregado porque a execução de scripts foi desabilitada | política de execução do Windows | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force` na mesma janela |
| `python` abre a Microsoft Store | atalho do Windows sem Python instalado | instale o Python de python.org e marque "Add to PATH"; o script usa o `py` launcher |
| `ensurepip is not available` / `No module named venv` | Debian/Ubuntu sem o pacote venv | `sudo apt install python3-venv` |
| `/health/ready` responde 503 | faltam modelos obrigatórios | `.venv/bin/python scripts/download_models.py --check` |
| `ImportError: libGL.so.1` | Linux mínimo sem bibliotecas gráficas | `sudo apt install libgl1 libglib2.0-0` |
| `$'\r': command not found` ao rodar `.sh` | arquivo com finais de linha do Windows | só acontece em clones antigos ou cópias por zip: `git config core.autocrlf input` e clone de novo |
| porta 8000 ocupada | outro serviço na porta | `./start.sh --port 8080` ou `.\start.ps1 -Port 8080` |
| "O primeiro administrador só pode ser criado na própria máquina" | acesso remoto ou Docker | `./scripts/configurar.sh primeira-vez` (Windows: `.\scripts\configurar.ps1 primeira-vez`; Docker: `docker compose exec visiovia python /opt/visiovia/scripts/configurar.py primeira-vez`) |
| Esqueci a senha do administrador | — | `./scripts/configurar.sh usuarios` → "Redefinir senha" (gera uma provisória) |
| câmera RTSP não abre | FFmpeg ausente ou URL errada | instale o FFmpeg (`apt`/`brew`/`winget install Gyan.FFmpeg`) e teste a URL no VLC |
