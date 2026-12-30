#!/usr/bin/env bash
set -euo pipefail

# Run 4 scenarios (clean, 30% sign_flip, 30% alie, 30% collusion_borderline) on 50 real Linux Docker containers.
# Usage:
#   sudo bash scripts/run_docker_50_attacks.sh /mnt/d/fliot_data/processed

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ $# -ge 1 ]]; then
  export FLIOT_DATA_DIR="$1"
elif [[ -z "${FLIOT_DATA_DIR:-}" ]]; then
  export FLIOT_DATA_DIR="/mnt/d/fliot_data/processed"
fi

if [[ ! -f "$FLIOT_DATA_DIR/nbaiot10_full/meta.json" ]]; then
  echo "ERROR: Dataset not found at FLIOT_DATA_DIR=$FLIOT_DATA_DIR" >&2
  exit 1
fi

# Dev-selected defense parameters (P1.3 — strictly tuned on dev split: c00_t10_r05_q22)
ROUNDS="${ROUNDS:-5}"
DEFENSE_FLAGS=(
  --cos-min 0.00
  --clip-tau 10.0
  --rel-tol 0.05
  --combined-rel-tol 0.05
  --quarantine-enter 0.22
  --quarantine-exit 0.27
  --alarm-k 3
)

mkdir -p "$REPO_DIR/results/docker_50dev_attacks"
WORKERS=()
for i in $(seq -w 0 49); do
  WORKERS+=("iot-dev-$i")
done

cleanup() {
  docker compose down >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Building fl-iot-50dev:latest with updated iot50/ code..."
docker compose build iot-dev-00

echo "Running clean baseline (50 containers)..."
docker compose up -d --no-build "${WORKERS[@]}"
docker compose run --rm coordinator python -m iot50.cli run-docker-mesh \
  --rounds "$ROUNDS" --attack-type none --attacker-ratio 0.0 \
  --out /results/docker_50dev_attacks/clean
docker stats --no-stream --format "table {{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}" > "$REPO_DIR/results/docker_50dev_attacks_stats.txt"
docker compose down

for ATK in sign_flip alie collusion_borderline; do
  echo "Running 30% $ATK (50 fresh containers, dev-tuned defense)..."
  docker compose up -d --no-build "${WORKERS[@]}"
  docker compose run --rm coordinator python -m iot50.cli run-docker-mesh \
    --rounds "$ROUNDS" --attack-type "$ATK" --attacker-ratio 0.30 \
    "${DEFENSE_FLAGS[@]}" \
    --out "/results/docker_50dev_attacks/${ATK}_30"
  docker compose down
done

echo "All 4 Docker 50-container scenarios completed under: $REPO_DIR/results/docker_50dev_attacks"
