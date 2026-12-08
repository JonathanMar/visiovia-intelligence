#!/usr/bin/env bash
# Instala o deploy contínuo do VisioVia nesta máquina (systemd de usuário, sem sudo).
#
#   ./deploy/local-cd/install.sh
#
# Cria uma cópia dedicada da main em ~/.local/share/visiovia-deploy/app (o servidor deixa de
# rodar da sua pasta de desenvolvimento, então trocar de branch não afeta o site). Modelos,
# vídeos, .env e os dados de validacao/ continuam sendo os da pasta de desenvolvimento.
# Pode rodar de novo para atualizar o script e as units.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEV="$(cd "$HERE/../.." && pwd)"
STATE="$HOME/.local/share/visiovia-deploy"
APP="$STATE/app"
CONF="$HOME/.config/visiovia"
UNITS="$HOME/.config/systemd/user"
SVC_REL="vision-platform/services/inference-service"
REMOTE="$(git -C "$DEV" remote get-url origin)"

mkdir -p "$STATE" "$CONF" "$UNITS" "$HOME/.local/bin"

if [[ ! -d "$APP/.git" ]]; then
  echo "• clonando a main em $APP"
  git clone -q --branch main "$REMOTE" "$APP"
fi

echo "• ligando modelos, vídeos e .env da pasta de desenvolvimento"
for d in models_local videos_local; do
  [[ -e "$DEV/$d" && ! -e "$APP/$d" ]] && ln -s "$DEV/$d" "$APP/$d"
done
[[ -e "$DEV/$SVC_REL/.env" && ! -e "$APP/$SVC_REL/.env" ]] && ln -s "$DEV/$SVC_REL/.env" "$APP/$SVC_REL/.env"

if [[ ! -f "$CONF/visiovia.env" ]]; then
  echo "• criando $CONF/visiovia.env"
  cat > "$CONF/visiovia.env" <<ENV
# Ambiente do serviço VisioVia (lido pelo systemd). Dados que não estão no git ficam na
# pasta de desenvolvimento, para não se perderem a cada deploy.
ZONES_PATH=$DEV/validacao/zonas.json
CAMPUS_LOCATIONS_PATH=$DEV/validacao/locais_campus.json
GROUND_TRUTH_PATH=$DEV/validacao/ground_truth.json
VENV_PY=$HOME/.venvs/visiovia-dev/bin/python
ENV
  chmod 600 "$CONF/visiovia.env"
fi

echo "• instalando script e units do systemd"
install -m 755 "$HERE/visiovia-deploy.sh" "$HOME/.local/bin/visiovia-deploy"
install -m 644 "$HERE/visiovia.service" "$HERE/visiovia-deploy.service" "$HERE/visiovia-deploy.timer" "$UNITS/"
systemctl --user daemon-reload
systemctl --user enable visiovia.service visiovia-deploy.timer > /dev/null
systemctl --user start visiovia-deploy.timer

if loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q "=no"; then
  loginctl enable-linger "$USER" 2>/dev/null \
    && echo "• linger ativado: o serviço continua rodando mesmo sem sessão aberta" \
    || echo "! não consegui ativar o linger; sem ele o serviço para quando você sai da sessão (rode: sudo loginctl enable-linger $USER)"
fi

if ss -ltn 2>/dev/null | grep -q ":${PORT:-8000} "; then
  if ! systemctl --user is-active -q visiovia.service; then
    echo
    echo "! A porta ${PORT:-8000} já está em uso (servidor iniciado à mão no terminal)."
    echo "  Pare ele (Ctrl+C no terminal ou ./stop.sh) e rode: systemctl --user start visiovia.service"
  fi
else
  systemctl --user start visiovia.service && echo "• serviço visiovia iniciado"
fi
echo
echo "Pronto. Comandos úteis:"
echo "  systemctl --user status visiovia           # servidor"
echo "  journalctl --user -u visiovia -f            # log do servidor"
echo "  journalctl --user -u visiovia-deploy -f     # log dos deploys"
echo "  systemctl --user start visiovia-deploy      # verificar a main agora"
echo "  touch ~/.config/visiovia/pausar-deploy      # pausar deploys (rm para voltar)"
