#!/usr/bin/env bash
# Deploy itax-copilot to a single Ubuntu VM behind Cloudflare + Caddy.
#   ./deploy/deploy.sh <ssh-host>
# The VM needs: caddy, passwordless sudo, ports 80/443 open. Secrets are NOT copied:
# create ~/itax-copilot/.env on the host (chmod 600) with NUGEN_API_KEY, MONGODB_URI,
# ITAX_MODEL_ID, ITAX_RATE_LIMIT_PER_MIN.
set -euo pipefail
HOST=${1:?usage: deploy.sh <ssh-host>}
cd "$(dirname "$0")/.."

rsync -az --delete \
  --exclude .venv/ --exclude _ref/ --exclude .git/ --exclude .state/ --exclude .env \
  --exclude data/raw/ --exclude __pycache__/ --exclude '.*_cache/' \
  ./ "$HOST":itax-copilot/

ssh "$HOST" 'set -e
  command -v ~/.local/bin/uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  cd ~/itax-copilot && test -f .env || { echo "missing ~/itax-copilot/.env"; exit 1; }
  ~/.local/bin/uv sync --frozen --no-dev
  mkdir -p .state
  sudo cp deploy/itax.service /etc/systemd/system/itax.service
  CF=$( (curl -fsS https://www.cloudflare.com/ips-v4; echo; curl -fsS https://www.cloudflare.com/ips-v6) | tr "\n" " ")
  sed "s|{\$CLOUDFLARE_IPS}.*|$CF|" deploy/Caddyfile | sudo tee /etc/caddy/Caddyfile >/dev/null
  sudo systemctl daemon-reload && sudo systemctl enable --now itax && sudo systemctl restart itax
  sudo systemctl reload caddy
  for i in $(seq 1 30); do curl -fs 127.0.0.1:8000/readyz && break; sleep 1; done; echo'
