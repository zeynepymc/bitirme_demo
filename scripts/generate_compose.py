"""Generate 50-service docker-compose.yml (iot-dev-00 .. iot-dev-49 + coordinator) for Linux & Windows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from iot50.hetero_data import build_50_device_manifest


def generate_compose(out_path: Path | None = None) -> Path:
    manifest = build_50_device_manifest()
    compose_path = out_path or (ROOT / "docker-compose.yml")
    manifest_out = ROOT / "devices_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Generated 50-container heterogeneous FL-IoT mesh (iot-dev-00 .. iot-dev-49)",
        "# Set FLIOT_DATA_DIR in .env or environment (e.g. /mnt/d/fliot_data/processed on Linux, D:/fliot_data/processed on Windows).",
        "services:",
    ]
    for entry in manifest:
        idx = entry["device_idx"]
        svc = entry["container_name"]
        rel = f"{entry['dataset']}/{entry['source_device_id']}.npz"
        profile_json = json.dumps({
            "profile": entry["profile"],
            "p_wake": entry["p_wake"],
            "local_epochs": entry["local_epochs"],
            "batch_size": entry["batch_size"],
            "mem_limit_kb": entry["mem_limit_kb"],
        }).replace('"', '\\"')
        lines.extend([
            f"  {svc}:",
            "    image: fl-iot-50dev:latest",
            "    build: .",
            f"    container_name: {svc}",
            '    restart: "no"',
            "    mem_limit: 128m",
            "    cpus: '0.25'",
            "    environment:",
            f"      - DEVICE_IDX={idx}",
            f"      - DEVICE_ID={entry['device_id']}",
            f"      - DATA_FILE=/data/{rel}",
            "      - HOST=0.0.0.0",
            "      - PORT=8000",
            f"      - PROFILE_JSON=\"{profile_json}\"",
            "      - MAX_TRAIN=800",
            "      - MAX_EVAL=600",
            "      - MAX_EVAL_ATTACKS=800",
            "    volumes:",
            "      - ${FLIOT_DATA_DIR:-/mnt/d/fliot_data/processed}:/data:ro",
            "    networks:",
            "      - iot_mesh",
        ])

    lines.extend([
        "  coordinator:",
        "    image: fl-iot-50dev:latest",
        "    build: .",
        "    container_name: iot-coordinator",
        '    restart: "no"',
        "    depends_on:",
    ])
    for entry in manifest:
        lines.append(f"      - {entry['container_name']}")
    lines.extend([
        '    command: ["python", "-m", "iot50.cli", "run-docker-mesh", "--out", "/results/docker_50dev"]',
        "    volumes:",
        "      - ./results:/results",
        "      - ./devices_manifest.json:/app/devices_manifest.json:ro",
        "    networks:",
        "      - iot_mesh",
        "",
        "networks:",
        "  iot_mesh:",
        "    driver: bridge",
        "",
    ])
    compose_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return compose_path


if __name__ == "__main__":
    p = generate_compose()
    print(f"Generated {p} with 50 IoT services + coordinator")
