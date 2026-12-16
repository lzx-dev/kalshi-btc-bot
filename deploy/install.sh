#!/usr/bin/env bash
# One-time (and safely repeatable) server setup for Ubuntu on EC2.
# Run from the repo root on the server:  bash deploy/install.sh
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_DIR="$(pwd)"

if [ "$REPO_DIR" != "/home/ubuntu/kalshi-btc-bot" ]; then
  echo "Expected the repo at /home/ubuntu/kalshi-btc-bot, found $REPO_DIR" >&2
  exit 1
fi

# Python environment for the project (the collector itself needs no packages).
# "venv --help" works even when the venv package is missing, so test ensurepip.
if ! python3 -c "import ensurepip" >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y python3-venv
fi
[ -d .venv ] || python3 -m venv .venv
if [ -s requirements.txt ]; then
  .venv/bin/pip install --quiet --upgrade pip
  .venv/bin/pip install --quiet -r requirements.txt
fi

mkdir -p data

sudo install -m 644 deploy/kalshi-collector.service /etc/systemd/system/kalshi-collector.service
sudo systemctl daemon-reload
sudo systemctl enable kalshi-collector
sudo systemctl restart kalshi-collector

sleep 3
systemctl --no-pager --lines=5 status kalshi-collector
