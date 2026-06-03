# Contribuindo com o VisioVia Intelligence

Obrigado pelo interesse em contribuir! Este documento descreve o processo para reportar bugs, sugerir melhorias e enviar Pull Requests.

---

## 📋 Pré-requisitos

- Python 3.10+
- Docker 24+ e Docker Compose v2+
- FFmpeg instalado localmente (para testes)
- Um modelo ONNX de detecção (veja `.env.example`)

---

## 🐛 Reportando Bugs

Antes de abrir uma issue, verifique se o problema já foi reportado.

Ao abrir uma issue, inclua:
- Versão do Python e OS
- Saída de logs relevantes
- Passos para reproduzir o problema
- Comportamento esperado vs. observado

---

## 🔀 Fluxo de trabalho de branches

```
main          ← branch estável (protegida)
  └── feature/nome-da-feature    ← desenvolvimento
  └── fix/nome-do-bug            ← correções
  └── chore/nome-da-tarefa       ← manutenção
```

### Convenção de commits (Conventional Commits)

```
feat(scope): descrição curta
fix(scope): descrição curta
chore(scope): descrição curta
docs(scope): descrição curta
refactor(scope): descrição curta
test(scope): descrição curta
```

**Exemplos:**
```
feat(inference): add dual-model helmet detection pipeline
fix(persistence): reconnect session after SQLAlchemy failure
chore(docker): add /data/frames volume to edge compose
```

---

## 🔧 Setup de desenvolvimento

```bash
# 1. Clone o repositório
git clone git@github.com:JonathanMar/visiovia-intelligence.git
cd visiovia-intelligence/vision-platform/services/inference-service

# 2. Crie o ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# 3. Instale dependências
pip install -r requirements.txt

# 4. Configure variáveis de ambiente
cp .env.example .env
# Edite .env com suas configurações

# 5. Rode o serviço
uvicorn main:app --reload
```

---

## ✅ Checklist antes de abrir um PR

- [ ] Código testado localmente
- [ ] Sem arquivos sensíveis commitados (`.env`, `*.pt`, `*.onnx`)
- [ ] Sem virtualenv (`env/`, `.venv/`) no commit
- [ ] Mensagem de commit no formato Conventional Commits
- [ ] README atualizado se houver mudança de comportamento

---

## ⚠️ Segurança

**NUNCA commite:**
- Arquivos `.env` com credenciais
- Senhas, tokens ou chaves de API
- Arquivos de pesos de modelos (`.pt`, `.onnx`) — use Git LFS ou GitHub Releases
- Ambientes virtuais Python (`env/`, `.venv/`)

---

## 📄 Licença

Ao contribuir, você concorda que sua contribuição será licenciada sob a [MIT License](./LICENSE).
