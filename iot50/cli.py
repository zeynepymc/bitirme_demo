"""CLI for fl-iot-50dev-docker."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .local_50proc_runner import run_docker_mesh_coordinator, run_live_50_processes
from .suite import run_full_50dev_suite


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="iot50.cli", description="50-device heterogeneous FL-IoT suite")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("run-all", help="Run 50 live HTTP processes + full experiment suite + report")
    pa.add_argument("--out", default="results/run_50dev")
    pa.add_argument("--rounds", type=int, default=6)
    pa.add_argument("--skip-live-50", action="store_true")
    pa.add_argument("--force", action="store_true")

    pl = sub.add_parser("run-live-50", help="Run only 50 live isolated HTTP worker processes")
    pl.add_argument("--rounds", type=int, default=4)
    pl.add_argument("--out", default="results/live_50proc.json")

    pd = sub.add_parser("run-docker-mesh", help="Coordinator targeting Docker Compose hostnames iot-dev-00..49")
    pd.add_argument("--manifest", default="/app/devices_manifest.json")
    pd.add_argument("--rounds", type=int, default=5)
    pd.add_argument("--out", default="/results/docker_50dev")

    args = p.parse_args(argv)
    if args.cmd == "run-all":
        run_full_50dev_suite(args.out, rounds=args.rounds, force=args.force, run_live_50=not args.skip_live_50)
        print(f"50-device suite complete: {args.out}")
        return 0
    if args.cmd == "run-live-50":
        res = run_live_50_processes(rounds=args.rounds)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        print(f"50 live HTTP workers complete: {out}")
        return 0
    if args.cmd == "run-docker-mesh":
        res = run_docker_mesh_coordinator(Path(args.manifest), rounds=args.rounds)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "docker_mesh_summary.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Docker 50-container mesh complete: {out}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
