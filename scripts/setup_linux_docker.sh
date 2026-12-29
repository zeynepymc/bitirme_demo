#!/usr/bin/env bash
set -euo pipefail

# Install Docker Engine + Compose plugin on Ubuntu/Debian/Mint Linux.
if command -v docker >/dev/null 2>&1; then
  echo "Docker already installed: $(docker --version)"
  docker compose version || true
  exit 0
fi

sudo apt-get update
sudo apt-get install -y ca-certificates curl
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker
echo "Docker Engine installed. Log out and log back in (or run: newgrp docker) so group changes take effect."
