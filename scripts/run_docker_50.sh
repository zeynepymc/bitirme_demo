#!/usr/bin/env bash
set -euo pipefail

# Run 50 real Docker containers on Linux dual-boot.
# Usage:
#   FLIOT_DATA_DIR=/media/$USER/DATA/fliot_data/processed bash scripts/run_docker_50.sh
#   or: bash scripts/run_docker_50.sh /mnt/d/fliot_data/processed

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ $# -ge 1 ]]; then
  export FLIOT_DATA_DIR="$1"
elif [[ -z "${FLIOT_DATA_DIR:-}" ]]; then
  export FLIOT_DATA_DIR="/mnt/d/fliot_data/processed"
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker is not installed. Run: bash scripts/setup_linux_docker.sh" >&2
  exit 1
fi

if [[ ! -f "$FLIOT_DATA_DIR/nbaiot10_full/meta.json" ]]; then
  echo "ERROR: Dataset not found at FLIOT_DATA_DIR=$FLIOT_DATA_DIR" >&2
  echo "Mount your Windows D: partition (read-only is fine) and pass its path:" >&2
  echo "  bash scripts/run_docker_50.sh /media/\$USER/<DISK_LABEL>/fliot_data/processed" >&2
  exit 1
fi

mkdir -p "$REPO_DIR/results"
echo "Using FLIOT_DATA_DIR=$FLIOT_DATA_DIR"
docker compose build iot-dev-00
docker compose up -d
echo "Started 50 IoT containers + coordinator. Streaming coordinator logs..."
docker compose logs -f coordinator
echo "Done. Results saved under: $REPO_DIR/results/docker_50dev"
echo "To stop and clean up: docker compose down"
