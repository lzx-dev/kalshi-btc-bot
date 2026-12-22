#!/usr/bin/env bash
# Pull the latest code from GitHub and restart only the services whose code changed.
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

changed="$(git diff --name-only "$before" "$after")"
restart_if_changed() {   # service name, then the files it runs
  local service="$1"; shift
  local file
  for file in "$@" "deploy/$service.service"; do
    if grep -qx "$file" <<<"$changed"; then
      sudo install -m 644 "deploy/$service.service" "/etc/systemd/system/$service.service"
      sudo systemctl daemon-reload
      sudo systemctl enable "$service"
      sudo systemctl restart "$service"
      echo "Restarted $service."
      return
    fi
  done
  echo "$service unchanged, left running."
}
restart_if_changed kalshi-collector collector.py
restart_if_changed kalshi-trades trades.py collector.py

echo "Updated ${before:0:7} -> ${after:0:7}."
