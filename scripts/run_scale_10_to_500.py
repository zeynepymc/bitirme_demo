"""10 -> 50 -> 300 -> 500 device scaling sweep run inside a single Docker image (no 500 containers!).

Reads FLIOT_DATA_DIR strictly read-only, uses vectorized make_trace_scaled with area ~ sqrt(n/50),
and measures round latency, analytical 512 KiB budget, per-device wire bytes (2,286 B * k),
AUROC, TPR, FPR, and 20% sign_flip resilience.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from iot50.defense import DefenseConfig
from iot50.hetero_data import build_scaled_fleet
from iot50.memory import compute_512kb_budget
from iot50.net_trace import make_trace_scaled
from iot50.simulator import run_50dev_experiment

DEV_CFG = DefenseConfig(cos_min=0.00, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05)


def main() -> int:
    t0 = time.perf_counter()
    data_root = Path(os.environ.get("FLIOT_DATA_DIR", "/data"))
    out_dir = ROOT / "results" / "final_experiments"
    demo_dir = ROOT / "docs" / "demo_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    scales = (10, 50, 300, 500)
    rounds = 5
    k_select = 6
    rows: List[dict] = []

    mem_adam = compute_512kb_budget(optimizer="adam", error_feedback=True, batch_size=32, n_peers=50)
    mem_sgdm = compute_512kb_budget(optimizer="sgd_momentum", error_feedback=True, batch_size=32, n_peers=50)
    mem_sgd = compute_512kb_budget(optimizer="sgd", error_feedback=True, batch_size=32, n_peers=50)

    for n in scales:
        print(f"=== Scaling n={n} (rounds={rounds}) ===", flush=True)
        # Keep memory compact at 300/500 while preserving real dataset distributions
        m_tr = 360 if n <= 50 else 220
        m_ev = 220 if n <= 50 else 140
        m_at = 260 if n <= 50 else 160
        manifest, bundle = build_scaled_fleet(
            data_root=data_root,
            n_devices=n,
            scale_seed=500,
            max_train=m_tr,
            max_eval=m_ev,
            max_eval_attacks=m_at,
        )
        pw_list = [float(m["p_wake"]) for m in manifest]
        trace = make_trace_scaled(
            777, n=n, rounds=rounds,
            cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03, "scale_area": True},
            p_wake_per_device=pw_list,
        )

        # Clean baseline
        r_clean = run_50dev_experiment(
            manifest, bundle, trace, rounds=rounds,
            defense_cfg=DEV_CFG, k_select=k_select,
            attack_type="none", attacker_ratio=0.0,
            quarantine_enter=0.22, quarantine_exit=0.27,
        )
        # 20% sign_flip resilience
        r_atk = run_50dev_experiment(
            manifest, bundle, trace, rounds=rounds,
            defense_cfg=DEV_CFG, k_select=k_select,
            attack_type="sign_flip", attacker_ratio=0.20,
            quarantine_enter=0.22, quarantine_exit=0.27,
        )

        mem_n = compute_512kb_budget(optimizer="adam", error_feedback=True, batch_size=32, n_peers=n)
        wire_per_dev_round = round(float(r_clean["wire_bytes_mean"]) * float(k_select), 1)
        row = {
            "n_devices": n,
            "rounds": rounds,
            "area_side": trace["area"],
            "round_sec_clean": round(float(r_clean["wall_sec"]) / rounds, 3),
            "round_sec_atk20": round(float(r_atk["wall_sec"]) / rounds, 3),
            "wall_sec_clean": r_clean["wall_sec"],
            "wall_sec_atk20": r_atk["wall_sec"],
            "wire_bytes_per_pkt": r_clean["wire_bytes_mean"],
            "wire_bytes_per_dev_round": wire_per_dev_round,
            "compression_ratio": r_clean["compression_ratio_mean"],
            "max_peak_reassembly_bytes": max(r_clean["max_peak_reassembly_bytes"], r_atk["max_peak_reassembly_bytes"]),
            "mem_adam_bytes_at_n": mem_n["overall_peak_bytes"],
            "mem_adam_pct_at_n": mem_n["utilization_pct"],
            "clean": r_clean["overall"],
            "sign_flip_20": {
                **r_atk["overall"],
                "honest_auroc": r_atk["honest_overall"]["auroc"],
                "honest_mse": r_atk["honest_overall"]["test_benign_mse"],
                "attacker_reject_rate": r_atk["attacker_reject_rate"],
                "honest_accept_rate": r_atk["honest_accept_rate"],
                "n_attackers": r_atk["n_attackers"],
            },
        }
        rows.append(row)
        print(
            f"  n={n:3d} | clean_auroc={row['clean']['auroc']:.4f} tpr={row['clean']['tpr']:.4f} fpr={row['clean']['fpr']:.4f} "
            f"| atk20_auroc={row['sign_flip_20']['auroc']:.4f} rej={row['sign_flip_20']['attacker_reject_rate']} "
            f"| r_sec={row['round_sec_clean']:.2f}s | wire/dev/r={wire_per_dev_round:.0f}B | mem={mem_n['utilization_pct']:.1f}%",
            flush=True,
        )

    payload = {
        "execution_mode": "single_docker_image_in_memory_simulator",
        "rounds": rounds,
        "k_select": k_select,
        "wall_sec_total": round(time.perf_counter() - t0, 2),
        "memory_512kb_ref_50": {
            "adam": mem_adam,
            "sgd_momentum": mem_sgdm,
            "sgd": mem_sgd,
        },
        "scales": rows,
    }
    (out_dir / "scale_10_to_500.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    (demo_dir / "scale_10_to_500.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    print(f"Saved scale results ({payload['wall_sec_total']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
