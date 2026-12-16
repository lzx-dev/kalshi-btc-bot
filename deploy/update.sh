#!/usr/bin/env bash
# Pull the latest code from GitHub and restart the collector.
# Run on the server:  bash deploy/update.sh
set -euo pipefail

cd "$(dirname "$0")/.."

before="$(git rev-parse HEAD)"
git pull --ff-only
after="$(git rev-parse HEAD)"

if [ "$before" = "$after" ]; then
  echo "Already up to date ($after)."
  exit 0
fi

if [ -s requirements.txt ]; then
  .venv/bin/pip install --quiet -r requirements.txt
fi

# Re-install the unit file in case it changed, then restart.
sudo install -m 644 deploy/kalshi-collector.service /etc/systemd/system/kalshi-collector.service
sudo systemctl daemon-reload
sudo systemctl restart kalshi-collector

echo "Updated ${before:0:7} -> ${after:0:7} and restarted the collector."
