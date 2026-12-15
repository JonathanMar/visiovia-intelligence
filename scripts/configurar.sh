#!/usr/bin/env bash
# Assistente de configuração (usuários, opções do .env, modelos). Ajuda: ./scripts/configurar.sh --help
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${VENV_PY:-${VENV_DIR:-$REPO_ROOT/.venv}/bin/python}"
[[ -x "$PY" ]] || { echo "Ambiente não encontrado ($PY). Rode antes: ./scripts/setup.sh" >&2; exit 1; }
exec "$PY" "$REPO_ROOT/scripts/configurar.py" "$@"
