"""CLI for fl-iot-50dev-docker."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .local_50proc_runner import run_docker_mesh_coordinator, run_live_50_processes
from .suite import run_full_50dev_suite


def _add_mesh_attack_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--attack-type",
        choices=("none", "sign_flip", "alie", "collusion_borderline", "sleeper", "low_and_slow", "sybil"),
        default="none",
    )
    parser.add_argument("--attacker-ratio", type=float, default=0.0)
    parser.add_argument("--attack-seed", type=int, default=200)
    parser.add_argument("--sleeper-activate-round", type=int, default=3)
    parser.add_argument("--sleeper-deactivate-round", type=int, default=None)
    parser.add_argument("--defense-off", action="store_true")
    parser.add_argument("--low-trust-budget", action="store_true")
    parser.add_argument("--low-trust-max-share", type=float, default=0.20)
    parser.add_argument("--disable-drift-detection", action="store_true")
    parser.add_argument("--progress-file", default=None)
    parser.add_argument("--cos-min", type=float, default=None)
    parser.add_argument("--clip-tau", type=float, default=None)
    parser.add_argument("--rel-tol", type=float, default=None)
    parser.add_argument("--combined-rel-tol", type=float, default=None)
    parser.add_argument("--quarantine-enter", type=float, default=0.15)
    parser.add_argument("--quarantine-exit", type=float, default=0.22)
    parser.add_argument("--alarm-k", type=int, default=3)
    parser.add_argument("--no-alarm", action="store_true")


def _build_defense_cfg_dict(args: argparse.Namespace) -> dict:
    if getattr(args, "defense_off", False):
        return {
            "use_clip": False,
            "use_cosine": False,
            "use_single_val": False,
            "use_trimmed_mean": False,
            "use_trust": False,
            "use_combined_val": False,
        }
    dcfg: dict = {}
    if args.cos_min is not None:
        dcfg["cos_min"] = float(args.cos_min)
    if args.clip_tau is not None:
        dcfg["clip_tau"] = float(args.clip_tau)
    if args.rel_tol is not None:
        dcfg["rel_tol"] = float(args.rel_tol)
    if args.combined_rel_tol is not None:
        dcfg["combined_rel_tol"] = float(args.combined_rel_tol)
    if getattr(args, "low_trust_budget", False):
        dcfg["use_low_trust_budget"] = True
        dcfg["low_trust_max_share"] = float(args.low_trust_max_share)
    return dcfg


def build_parser() -> argparse.ArgumentParser:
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
    _add_mesh_attack_args(pl)

    pd = sub.add_parser("run-docker-mesh", help="Coordinator targeting Docker Compose hostnames iot-dev-00..49")
    pd.add_argument("--manifest", default="/app/devices_manifest.json")
    pd.add_argument("--rounds", type=int, default=5)
    pd.add_argument("--out", default="/results/docker_50dev")
    _add_mesh_attack_args(pd)
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if args.cmd == "run-all":
        run_full_50dev_suite(args.out, rounds=args.rounds, force=args.force, run_live_50=not args.skip_live_50)
        print(f"50-device suite complete: {args.out}")
        return 0
    if args.cmd == "run-live-50":
        res = run_live_50_processes(
            rounds=args.rounds,
            attack_type=args.attack_type,
            attacker_ratio=args.attacker_ratio,
            attack_seed=args.attack_seed,
            defense_cfg=_build_defense_cfg_dict(args),
            quarantine_enter=args.quarantine_enter,
            quarantine_exit=args.quarantine_exit,
            run_alarm=not args.no_alarm,
            alarm_k=args.alarm_k,
            sleeper_activate_round=args.sleeper_activate_round,
            sleeper_deactivate_round=args.sleeper_deactivate_round,
            sybil_rotate_ids=(args.attack_type == "sybil"),
            enable_drift_detection=not args.disable_drift_detection,
            progress_file=Path(args.progress_file) if args.progress_file else None,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        print(f"50 live HTTP workers complete: {out}")
        return 0
    if args.cmd == "run-docker-mesh":
        res = run_docker_mesh_coordinator(
            Path(args.manifest),
            rounds=args.rounds,
            attack_type=args.attack_type,
            attacker_ratio=args.attacker_ratio,
            attack_seed=args.attack_seed,
            defense_cfg=_build_defense_cfg_dict(args),
            quarantine_enter=args.quarantine_enter,
            quarantine_exit=args.quarantine_exit,
            run_alarm=not args.no_alarm,
            alarm_k=args.alarm_k,
            sleeper_activate_round=args.sleeper_activate_round,
            sleeper_deactivate_round=args.sleeper_deactivate_round,
            sybil_rotate_ids=(args.attack_type == "sybil"),
            enable_drift_detection=not args.disable_drift_detection,
            progress_file=Path(args.progress_file) if args.progress_file else None,
        )
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "docker_mesh_summary.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Docker 50-container mesh complete: {out}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
