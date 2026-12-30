"""Run Torii (medbiot9) train-only normalization + advanced 50-device experiments:
- Torii (medbiot9) scale alignment (dev-selected, one-shot held-out test comparison)
- Sleeper (continuous 12r drift ON vs OFF, repentant 16r quarantine + forgiveness)
- Low-and-Slow (gossip_no_def vs single_val_only vs full_defense_drift)
- Sybil + low_trust_budget (OFF vs ON, rotating IDs)
- Cold-Start (10% = 5 new devices joining mid-run at round 4)

Saves full results to results/final_experiments/advanced_summary.json
and compact dashboard replay files to docs/demo_data/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from iot50.alarm import evaluate_k_of_n_alarm_scenario
from iot50.defense import DefenseConfig
from iot50.hetero_data import apply_device_train_robust_norm, load_50_heterogeneous_fleet
from iot50.net_trace import make_trace_50
from iot50.simulator import run_50dev_experiment

# Dev-selected defense from P1.3 (c00_t10_r05_q22)
DEV_DEF_KW = dict(cos_min=0.00, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05)
DEV_QE = 0.22
DEV_QX = 0.27


def _weighted_non_torii(by_dataset: dict) -> dict:
    rows = [v for k, v in by_dataset.items() if k != "medbiot9"]
    tot = sum(v["count"] for v in rows)
    return {
        "count": tot,
        "test_benign_mse": round(sum(v["test_benign_mse"] * v["count"] for v in rows) / tot, 6),
        "fpr": round(sum(v["fpr"] * v["count"] for v in rows) / tot, 6),
        "tpr": round(sum(v["tpr"] * v["count"] for v in rows) / tot, 6),
        "auroc": round(sum(v["auroc"] * v["count"] for v in rows) / tot, 6),
    }


def main() -> int:
    t0 = time.perf_counter()
    data_root = Path(os.environ.get("FLIOT_DATA_DIR", "/mnt/d/fliot_data/processed"))
    out_dir = ROOT / "results" / "final_experiments"
    demo_dir = ROOT / "docs" / "demo_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    manifest, raw_bundle = load_50_heterogeneous_fleet(data_root, max_train=600, max_eval=400, max_eval_attacks=500)
    pw_list = [float(m["p_wake"]) for m in manifest]
    trace_16 = make_trace_50(
        777, n=50, rounds=16,
        cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03},
        p_wake_per_device=pw_list,
    )
    def _sub_trace(r: int) -> dict:
        return {**trace_16, "rounds": r, "round_records": trace_16["round_records"][:r]}

    # 1. Torii (medbiot9) train-only normalization comparison
    print("=== 1. Torii (medbiot9) Train-Only Normalization ===", flush=True)
    norm_candidates = [
        ("raw", "none", None, 1.0),
        ("medbiot9_robust_iqr", "device_robust_iqr", {"medbiot9"}, 1.0),
        ("medbiot9_robust_asinh", "device_robust_asinh", {"medbiot9"}, 1.0),
        ("all50_robust_asinh", "device_robust_asinh", None, 1.0),
    ]
    torii_results: List[dict] = []
    dev_cfg = DefenseConfig(**DEV_DEF_KW)
    for name, mode, targets, floor in norm_candidates:
        b = apply_device_train_robust_norm(manifest, raw_bundle, mode=mode, iqr_floor=floor, target_datasets=targets)
        r = run_50dev_experiment(
            manifest, b, _sub_trace(6), rounds=6,
            defense_cfg=dev_cfg, attack_type="none", attacker_ratio=0.0,
            quarantine_enter=DEV_QE, quarantine_exit=DEV_QX,
        )
        rec = {
            "name": name,
            "mode": mode,
            "target": "all50" if targets is None else sorted(targets)[0],
            "iqr_floor": floor,
            "overall": r["overall"],
            "medbiot9_5": r["by_dataset"]["medbiot9"],
            "non_medbiot9_45": _weighted_non_torii(r["by_dataset"]),
            "by_dataset": r["by_dataset"],
        }
        torii_results.append(rec)
        print(
            f"  {name:22s} | med9_mse={rec['medbiot9_5']['test_benign_mse']:7.2f} "
            f"med9_auroc={rec['medbiot9_5']['auroc']:.4f} | "
            f"non45_auroc={rec['non_medbiot9_45']['auroc']:.4f} | "
            f"all50_mse={rec['overall']['test_benign_mse']:6.2f} all50_auroc={rec['overall']['auroc']:.4f}",
            flush=True,
        )

    # 2. Sleeper (12r continuous: drift ON vs OFF; 16r repentant: quarantine + forgiveness)
    print("=== 2. Sleeper Attack + Asymmetric Trust + Behavior Change ===", flush=True)
    sleeper_cont_on = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(12), rounds=12,
        defense_cfg=dev_cfg, attack_type="sleeper", attacker_ratio=0.30,
        sleeper_activate_round=4, sleeper_deactivate_round=None,
        quarantine_enter=DEV_QE, quarantine_exit=DEV_QX,
        enable_drift_detection=True, record_round_history=True,
    )
    sleeper_cont_off = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(12), rounds=12,
        defense_cfg=dev_cfg, attack_type="sleeper", attacker_ratio=0.30,
        sleeper_activate_round=4, sleeper_deactivate_round=None,
        quarantine_enter=DEV_QE, quarantine_exit=DEV_QX,
        enable_drift_detection=False, record_round_history=True,
    )
    sleeper_repentant = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(16), rounds=16,
        defense_cfg=dev_cfg, attack_type="sleeper", attacker_ratio=0.30,
        sleeper_activate_round=4, sleeper_deactivate_round=8,
        quarantine_enter=DEV_QE, quarantine_exit=DEV_QX,
        enable_drift_detection=True, record_round_history=True,
    )
    for tag, res in [("cont_drift_on", sleeper_cont_on), ("cont_drift_off", sleeper_cont_off), ("repentant_16r", sleeper_repentant)]:
        print(
            f"  sleeper_{tag:15s} | atk_rej={res['attacker_reject_rate']} "
            f"drift={res['drift_alerts_total']} (atk={res['drift_alerts_on_attackers']}, hon={res['drift_alerts_on_honest']}) "
            f"auroc={res['overall']['auroc']:.4f} hon_mse={res['honest_overall']['test_benign_mse']:.2f}",
            flush=True,
        )

    # 3. Low-and-Slow (10r, 30%)
    print("=== 3. Low-and-Slow Attack (10 rounds, 30%) ===", flush=True)
    ls_no_def = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(10), rounds=10,
        defense_cfg=DefenseConfig(use_clip=False, use_cosine=False, use_single_val=False, use_trimmed_mean=False, use_trust=False, use_combined_val=False),
        attack_type="low_and_slow", attacker_ratio=0.30, record_round_history=True,
    )
    ls_single_only = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(10), rounds=10,
        defense_cfg=DefenseConfig(use_clip=True, use_cosine=False, use_single_val=True, use_trimmed_mean=False, use_trust=False, use_combined_val=False, rel_tol=0.05),
        attack_type="low_and_slow", attacker_ratio=0.30, record_round_history=True,
    )
    ls_full_def = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(10), rounds=10,
        defense_cfg=dev_cfg, attack_type="low_and_slow", attacker_ratio=0.30,
        quarantine_enter=DEV_QE, quarantine_exit=DEV_QX,
        enable_drift_detection=True, record_round_history=True,
    )
    for tag, res in [("no_def", ls_no_def), ("single_val_only", ls_single_only), ("full_def_drift", ls_full_def)]:
        print(
            f"  low_slow_{tag:16s} | mse={res['overall']['test_benign_mse']:6.2f} "
            f"hon_mse={res['honest_overall']['test_benign_mse']:6.2f} "
            f"atk_rej={res['attacker_reject_rate']} comb_rej={res['combined_rejected']} auroc={res['overall']['auroc']:.4f}",
            flush=True,
        )

    # 4. Sybil + low_trust_budget (8r, 30% rotating IDs)
    print("=== 4. Sybil + Low-Trust Budget (8 rounds, 30% rotating IDs) ===", flush=True)
    sybil_budget_off = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(8), rounds=8,
        defense_cfg=DefenseConfig(**DEV_DEF_KW, use_low_trust_budget=False),
        attack_type="sybil", attacker_ratio=0.30, sybil_rotate_ids=True,
        quarantine_enter=DEV_QE, quarantine_exit=DEV_QX,
        enable_drift_detection=True, record_round_history=True,
    )
    sybil_budget_on = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(8), rounds=8,
        defense_cfg=DefenseConfig(**DEV_DEF_KW, use_low_trust_budget=True, low_trust_threshold=0.30, low_trust_max_share=0.20),
        attack_type="sybil", attacker_ratio=0.30, sybil_rotate_ids=True,
        quarantine_enter=DEV_QE, quarantine_exit=DEV_QX,
        enable_drift_detection=True, record_round_history=True,
    )
    for tag, res in [("budget_off", sybil_budget_off), ("budget_on_20pct", sybil_budget_on)]:
        print(
            f"  sybil_{tag:16s} | mse={res['overall']['test_benign_mse']:6.2f} "
            f"hon_mse={res['honest_overall']['test_benign_mse']:6.2f} "
            f"lt_hits={res['low_trust_budget_hits_total']} atk_rej={res['attacker_reject_rate']} auroc={res['overall']['auroc']:.4f}",
            flush=True,
        )

    # 5. Cold Start (10% = 5 new devices join at round 4)
    print("=== 5. Cold Start (10% = 5 new devices join at round 4) ===", flush=True)
    cold_start = run_50dev_experiment(
        manifest, raw_bundle, _sub_trace(10), rounds=10,
        defense_cfg=dev_cfg, attack_type="none", attacker_ratio=0.0,
        cold_start_ratio=0.10, cold_start_join_round=4,
        quarantine_enter=DEV_QE, quarantine_exit=DEV_QX,
        record_round_history=True,
    )
    print(
        f"  cold_start_10pct | n_cold={cold_start['cold_start_count']} "
        f"r4_cs_mse={cold_start['round_history'][4]['cold_start_dev_mse']} "
        f"r9_cs_mse={cold_start['round_history'][9]['cold_start_dev_mse']} "
        f"r9_cs_auroc={cold_start['round_history'][9]['cold_start_auroc']}",
        flush=True,
    )

    # 6. Synthetic k-of-n reference matrix for Fig 8 comparison
    alarm_synthetic = evaluate_k_of_n_alarm_scenario(
        n_devices=50, n_windows=40, k_values=(2, 3, 4), malicious_ratio=0.30,
    )

    summary = {
        "wall_sec_total": round(time.perf_counter() - t0, 2),
        "defense_params": {**DEV_DEF_KW, "quarantine_enter": DEV_QE, "quarantine_exit": DEV_QX},
        "torii_normalization": torii_results,
        "sleeper": {
            "continuous_drift_on": sleeper_cont_on,
            "continuous_drift_off": sleeper_cont_off,
            "repentant_16r": sleeper_repentant,
        },
        "low_and_slow": {
            "no_def": ls_no_def,
            "single_val_only": ls_single_only,
            "full_def_drift": ls_full_def,
        },
        "sybil": {
            "budget_off": sybil_budget_off,
            "budget_on_20pct": sybil_budget_on,
        },
        "cold_start_10pct": cold_start,
        "alarm_synthetic_ref": alarm_synthetic,
    }
    out_path = out_dir / "advanced_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8", newline="\n")

    # Compact dashboard data snapshots (committed to git)
    (demo_dir / "sybil_30.json").write_text(json.dumps({
        "id": "sybil_30",
        "title": "%30 Sybil + Düşük-Güven Bütçesi",
        "source": "simulator_50dev_real_data",
        "budget_off": sybil_budget_off,
        "budget_on": sybil_budget_on,
    }, indent=2), encoding="utf-8", newline="\n")
    (demo_dir / "cold_start_10.json").write_text(json.dumps({
        "id": "cold_start_10",
        "title": "%10 Soğuk Başlangıç (5 Yeni Cihaz)",
        "source": "simulator_50dev_real_data",
        "summary": cold_start,
    }, indent=2), encoding="utf-8", newline="\n")
    (demo_dir / "k_of_n_alarm.json").write_text(json.dumps({
        "id": "k_of_n_alarm",
        "title": "k-of-n Ortak Alarm Matrisi",
        "source": "real_50dev_plus_synthetic_ref",
        "synthetic_ref": alarm_synthetic,
    }, indent=2), encoding="utf-8", newline="\n")

    print(f"Saved: {out_path} ({summary['wall_sec_total']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
