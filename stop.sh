#!/usr/bin/env bash
# Para o VisioVia Intelligence (inference-service) iniciado pelo ./start.sh.
# Uso:
#   ./stop.sh                # para o serviço na porta 8000
#   ./stop.sh --port 8080    # para o serviço em outra porta
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="$REPO_ROOT/vision-platform/services/inference-service"

PORT="${PORT:-8000}"
FORCE="false"

usage() {
  cat <<EOF
Uso: ./stop.sh [opções]

Opções:
  --port <porta>   Porta HTTP do serviço (padrão: 8000)
  --force          Envia SIGKILL imediatamente (sem aguardar encerramento gracioso)
  -h, --help       Exibe esta ajuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="${2:-}"
      shift 2
      ;;
    --force)
      FORCE="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Opção desconhecida: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

find_pids() {
  local pids=""

  if command -v lsof >/dev/null 2>&1; then
    pids="$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
  fi

  if [[ -z "$pids" ]] && command -v ss >/dev/null 2>&1; then
    pids="$(ss -ltnp "sport = :$PORT" 2>/dev/null | sed -n 's/.*pid=\([0-9]\+\).*/\1/p' | sort -u || true)"
  fi

  if [[ -z "$pids" ]] && command -v fuser >/dev/null 2>&1; then
    pids="$(fuser -n tcp "$PORT" 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$' || true)"
  fi

  # Fallback: processo uvicorn main:app deste serviço
  if [[ -z "$pids" ]]; then
    pids="$(pgrep -af "uvicorn main:app" 2>/dev/null | awk -v dir="$SERVICE_DIR" 'index($0, dir) {print $1}' || true)"
  fi
  if [[ -z "$pids" ]]; then
    pids="$(pgrep -af "uvicorn main:app" 2>/dev/null | awk '{print $1}' || true)"
  fi

  # Mantém apenas PIDs vivos e únicos
  local out=()
  local pid
  for pid in $pids; do
    if kill -0 "$pid" 2>/dev/null; then
      out+=("$pid")
    fi
  done
  printf '%s\n' "${out[@]:-}" | awk 'NF && !seen[$1]++'
}

PIDS="$(find_pids)"

if [[ -z "$PIDS" ]]; then
  echo "VisioVia: nenhum serviço encontrado na porta $PORT."
  exit 0
fi

echo "============================================================"
echo "VisioVia Intelligence — Encerrando serviço"
echo "Porta : $PORT"
echo "PIDs  : $(echo "$PIDS" | tr '\n' ' ')"
echo "============================================================"

if [[ "$FORCE" == "true" ]]; then
  echo "Enviando SIGKILL..."
  kill -9 $PIDS 2>/dev/null || true
else
  echo "Enviando SIGTERM (encerramento gracioso)..."
  kill $PIDS 2>/dev/null || true

  # Aguarda até 10s
  for _ in $(seq 1 20); do
    sleep 0.5
    STILL=""
    for pid in $PIDS; do
      if kill -0 "$pid" 2>/dev/null; then
        STILL+="$pid "
      fi
    done
    PIDS="${STILL%% }"
    [[ -z "$PIDS" ]] && break
  done

  if [[ -n "$PIDS" ]]; then
    echo "Processo ainda ativo, enviando SIGKILL: $PIDS"
    kill -9 $PIDS 2>/dev/null || true
  fi
fi

# Confirma
sleep 0.2
REMAINING="$(find_pids || true)"
if [[ -n "$REMAINING" ]]; then
  echo "Aviso: ainda há processo(s) na porta $PORT: $(echo "$REMAINING" | tr '\n' ' ')" >&2
  exit 1
fi

echo "Serviço encerrado com sucesso."
