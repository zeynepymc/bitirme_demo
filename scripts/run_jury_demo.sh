#!/usr/bin/env bash
set -euo pipefail

# Tek komutlu jüri demosu:
# 50 gerçek Docker container'ını (iot-dev-00..49) ve canlı dashboard'u (http://localhost:8500) açar.
# Ctrl+C ile her şeyi temiz biçimde kapatır (docker compose down).

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ $# -ge 1 ]]; then
  export FLIOT_DATA_DIR="$1"
elif [[ -z "${FLIOT_DATA_DIR:-}" ]]; then
  export FLIOT_DATA_DIR="/mnt/d/fliot_data/processed"
fi

if [[ ! -f "$FLIOT_DATA_DIR/nbaiot10_full/meta.json" ]]; then
  echo "UYARI: FLIOT_DATA_DIR=$FLIOT_DATA_DIR bulunamadı."
  echo "Dashboard Replay modunda açılacak (gerçek kayıtlı koşularla)."
  START_DOCKER=0
else
  START_DOCKER=1
fi

cleanup() {
  echo ""
  echo "Kapatılıyor: Docker container'ları temizleniyor..."
  if [[ "$START_DOCKER" -eq 1 ]]; then
    docker compose down >/dev/null 2>&1 || true
  fi
  echo "Temiz kapatma tamamlandı."
}
trap cleanup EXIT INT TERM

if [[ "$START_DOCKER" -eq 1 ]]; then
  WORKERS=()
  for i in $(seq -w 0 49); do
    WORKERS+=("iot-dev-$i")
  done
  echo "50 gerçek IoT Docker container'ı başlatılıyor (salt-okunur: $FLIOT_DATA_DIR)..."
  docker compose up -d --no-build "${WORKERS[@]}"
fi

PY_BIN="$REPO_DIR/.venv/bin/python"
if [[ ! -x "$PY_BIN" ]]; then
  PY_BIN="python3"
fi

echo "Canlı Jüri Demo Paneli başlatılıyor: http://localhost:8500"
echo "Durdurmak için Ctrl+C tuşlarına basın."
"$PY_BIN" "$REPO_DIR/dashboard/server.py"
