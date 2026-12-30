#!/usr/bin/env bash
set -euo pipefail

# Run 6 real scenarios on 50 real Linux Docker containers (no sudo required when user is in docker group).
# Outputs go to results/docker_50dev_final/ and summary stats to docs/docker_50_stats_summary.json.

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

OUT_ROOT="$REPO_DIR/results/docker_50dev_final"
mkdir -p "$OUT_ROOT"

# Dev-selected defense parameters (P1.3 — strictly tuned on dev split: c00_t10_r05_q22)
DEFENSE_FLAGS=(
  --cos-min 0.00
  --clip-tau 10.0
  --rel-tol 0.05
  --combined-rel-tol 0.05
  --quarantine-enter 0.22
  --quarantine-exit 0.27
  --alarm-k 3
)

WORKERS=()
for i in $(seq -w 0 49); do
  WORKERS+=("iot-dev-$i")
done

cleanup() {
  docker compose down >/dev/null 2>&1 || true
}
trap cleanup EXIT

run_scenario() {
  local NAME="$1"
  local ROUNDS="$2"
  shift 2
  echo "=== [50-Container Docker] Scenario: $NAME (rounds=$ROUNDS) ==="
  docker compose up -d --no-build "${WORKERS[@]}" >/dev/null
  mkdir -p "$OUT_ROOT/$NAME"

  if [[ "$NAME" == "clean" ]]; then
    # Start coordinator in background so we can capture live mid-run docker stats too
    docker compose run --rm --name iot-coord-stats coordinator python -m iot50.cli run-docker-mesh \
      --rounds "$ROUNDS" "$@" \
      --out "/results/docker_50dev_final/$NAME" &
    local CPID=$!
    sleep 10
    docker stats --no-stream --format "{{.Name}}|{{.MemUsage}}|{{.CPUPerc}}" > "$OUT_ROOT/docker_stats_midrun.txt" || true
    wait "$CPID"
    docker stats --no-stream --format "{{.Name}}|{{.MemUsage}}|{{.CPUPerc}}" > "$OUT_ROOT/docker_stats_postrun.txt" || true
  else
    docker compose run --rm coordinator python -m iot50.cli run-docker-mesh \
      --rounds "$ROUNDS" "$@" \
      --out "/results/docker_50dev_final/$NAME"
  fi
  docker compose down >/dev/null
}

run_scenario "clean" 6 --attack-type none --attacker-ratio 0.0 "${DEFENSE_FLAGS[@]}"
run_scenario "sign_flip_30_no_def" 6 --attack-type sign_flip --attacker-ratio 0.30 --defense-off
run_scenario "sign_flip_30_full_def" 6 --attack-type sign_flip --attacker-ratio 0.30 "${DEFENSE_FLAGS[@]}"
run_scenario "alie_30_full_def" 6 --attack-type alie --attacker-ratio 0.30 "${DEFENSE_FLAGS[@]}"
run_scenario "sleeper_30_full_def" 8 --attack-type sleeper --attacker-ratio 0.30 --sleeper-activate-round 3 "${DEFENSE_FLAGS[@]}"
run_scenario "collusion_30_full_def" 6 --attack-type collusion_borderline --attacker-ratio 0.30 "${DEFENSE_FLAGS[@]}"

echo "=== All 6 real 50-container Docker scenarios complete under $OUT_ROOT ==="
