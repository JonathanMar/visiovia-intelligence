#!/usr/bin/env bash
# Deploy contínuo por "pull" (rodado pelo timer visiovia-deploy.timer a cada 2 min).
#
# Quando a main do GitHub muda E a esteira de testes (GitHub Actions) passou nesse commit:
#   1. atualiza a cópia dedicada (~/.local/share/visiovia-deploy/app) para o commit novo;
#   2. roda os testes unitários aqui também (mesmos modelos/vídeos da máquina);
#   3. reinicia o serviço visiovia.service e confere /health/live;
#   4. se algo falhar, volta para o commit anterior e reinicia de novo (rollback).
#
# Por que pull e não runner self-hosted: o repositório é público; um runner aqui poderia
# executar código vindo de PR de fork. Aqui só roda o que já está na main e passou no CI.
#
# Pausar: touch ~/.config/visiovia/pausar-deploy   (ex.: durante uma gravação longa)
# Logs:   journalctl --user -u visiovia-deploy -f
set -euo pipefail

REPO_SLUG="${VISIOVIA_REPO:-JonathanMar/visiovia-intelligence}"
STATE="${VISIOVIA_DEPLOY_DIR:-$HOME/.local/share/visiovia-deploy}"
APP="$STATE/app"
PY="${VENV_PY:-$HOME/.venvs/visiovia-dev/bin/python}"
HEALTH="http://127.0.0.1:${PORT:-8000}/health/live"
REQUIRED_CHECKS=("Testes unitários (pytest)" "Sintaxe do JavaScript das páginas")

log() { echo "[deploy] $*"; }

if [[ -e "$HOME/.config/visiovia/pausar-deploy" ]]; then
  log "pausado (~/.config/visiovia/pausar-deploy existe)"; exit 0
fi

mkdir -p "$STATE"
exec 9>"$STATE/deploy.lock"
flock -n 9 || { log "outro deploy em andamento"; exit 0; }

cd "$APP"
git fetch -q origin main
NEW="$(git rev-parse origin/main)"
CUR="$(git rev-parse HEAD)"
[[ "$NEW" == "$CUR" ]] && exit 0
if [[ "$(cat "$STATE/falhou" 2>/dev/null || true)" == "$NEW" ]]; then
  exit 0   # este commit já falhou aqui; espera o próximo
fi

# ── 1. A esteira do GitHub passou neste commit? ─────────────────────────────
CHECKS_JSON="$(curl -fsS --max-time 20 -H "Accept: application/vnd.github+json" \
  "https://api.github.com/repos/$REPO_SLUG/commits/$NEW/check-runs?per_page=100")" || {
  log "não consegui consultar o GitHub; tento de novo no próximo ciclo"; exit 0; }
CI="$(printf '%s' "$CHECKS_JSON" | "$PY" -c '
import json, sys
need = sys.argv[1:]
runs = {r["name"]: r for r in json.load(sys.stdin).get("check_runs", [])}
if any(n not in runs or runs[n]["status"] != "completed" for n in need):
    print("pendente")
elif all(runs[n]["conclusion"] == "success" for n in need):
    print("ok")
else:
    print("falhou")
' "${REQUIRED_CHECKS[@]}")"
case "$CI" in
  pendente) log "main em ${NEW:0:7}: esteira ainda não terminou (ou não existe); aguardando"; exit 0 ;;
  falhou)   log "main em ${NEW:0:7}: esteira FALHOU no GitHub; não implanto"; echo "$NEW" > "$STATE/falhou"; exit 0 ;;
esac

log "implantando ${CUR:0:7} → ${NEW:0:7} ($(git log -1 --format=%s "$NEW"))"

rollback() {
  log "ROLLBACK para ${CUR:0:7}: $1"
  git -c advice.detachedHead=false checkout -q --detach "$CUR"
  systemctl --user restart visiovia.service || true
  echo "$NEW" > "$STATE/falhou"
  exit 1
}

# ── 2. Testes nesta máquina ─────────────────────────────────────────────────
git -c advice.detachedHead=false checkout -q --detach "$NEW"
if ! RTSP_URL=disabled://deploy "$PY" -m pytest vision-platform/tests/unit -q -p no:cacheprovider \
      > "$STATE/ultimo-teste.log" 2>&1; then
  tail -n 15 "$STATE/ultimo-teste.log"
  rollback "testes locais falharam (veja $STATE/ultimo-teste.log)"
fi

# ── 3. Reinicia e confere a saúde ───────────────────────────────────────────
systemctl --user restart visiovia.service
for _ in $(seq 1 60); do
  if curl -fsS --max-time 2 "$HEALTH" > /dev/null 2>&1; then
    echo "$NEW" > "$STATE/implantado"
    log "OK: ${NEW:0:7} no ar"
    exit 0
  fi
  sleep 2
done
rollback "o serviço não respondeu em $HEALTH"
