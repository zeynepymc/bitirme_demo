"""P1.2 (medbiot9/Torii scale anomaly), P1.3 (dev-only defense tuning + one-shot held-out test),
and P1.1 (live 50-process HTTP attack + alarm verification).

Strictly read-only on FLIOT_DATA_DIR and strictly SRS-ICI-02 compliant:
- Defense parameter selection inspects ONLY `dev_mse`, `honest_accept_rate`, and `attacker_reject_rate`
  (zero access to `test_benign`, `test_attack`, `fpr`, `tpr`, or `auroc` during selection).
- Test metrics are computed ONCE at the end comparing baseline vs the single dev-selected winner.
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

from iot50.defense import DefenseConfig
from iot50.hetero_data import load_50_heterogeneous_fleet
from iot50.local_50proc_runner import run_live_50_processes
from iot50.net_trace import make_trace_50
from iot50.simulator import run_50dev_experiment


def run_p1_2_torii_analysis(data_root: Path, manifest: List[dict], bundle: Dict[str, dict]) -> dict:
    scaler_stats: dict = {}
    for ds in ("nbaiot10_full", "medbiot32_mac", "medbiot9", "nbaiot30_dirichlet_a01"):
        mp = data_root / ds / "meta.json"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        sc = meta.get("scaler", {})
        iqr = np.asarray(sc.get("iqr", []), dtype=np.float64)
        med = np.asarray(sc.get("median", []), dtype=np.float64)
        iqr_min = float(sc.get("iqr_min", 0.01))
        scaler_stats[ds] = {
            "iqr_min": iqr_min,
            "n_cols": int(len(iqr)),
            "n_cols_at_iqr_min": int(np.sum(np.isclose(iqr, iqr_min, rtol=1e-6, atol=1e-9))) if len(iqr) else 0,
            "iqr_p10": round(float(np.percentile(iqr, 10)), 6) if len(iqr) else None,
            "iqr_p50": round(float(np.percentile(iqr, 50)), 6) if len(iqr) else None,
            "iqr_p90": round(float(np.percentile(iqr, 90)), 6) if len(iqr) else None,
            "iqr_max": round(float(iqr.max()), 4) if len(iqr) else None,
            "med_abs_max": round(float(np.abs(med).max()), 4) if len(med) else None,
        }

    # Per-dataset split scale summary + detailed per-device stats for medbiot9
    by_ds: Dict[str, List[dict]] = {}
    torii_details: List[dict] = []
    for m in manifest:
        sp = bundle[m["device_id"]]
        split_info = {}
        for k in ("train", "dev", "accept_val", "cal", "test_benign", "test_attack"):
            a = sp[k]
            if len(a) == 0:
                continue
            abs_a = np.abs(a)
            row_l2 = np.linalg.norm(a, axis=1)
            split_info[k] = {
                "n": int(len(a)),
                "max_abs": round(float(abs_a.max()), 3),
                "p99_abs": round(float(np.percentile(abs_a, 99)), 3),
                "std": round(float(a.std()), 3),
                "frac_gt_100": round(float((abs_a > 100.0).mean()), 6),
                "frac_rows_gt_50": round(float((abs_a.max(axis=1) > 50.0).mean()), 4),
                "mean_sq": round(float(np.mean(a * a)), 3),
                "median_l2": round(float(np.median(row_l2)), 3),
                "p99_l2": round(float(np.percentile(row_l2, 99)), 3),
            }
        rec = {"device_id": m["device_id"], "source_device_id": m["source_device_id"], "splits": split_info}
        by_ds.setdefault(m["dataset"], []).append(rec)
        if m["dataset"] == "medbiot9":
            # Identify top extreme feature indices on train/test_benign
            tr_max = np.abs(sp["train"]).max(axis=0)
            tb_max = np.abs(sp["test_benign"]).max(axis=0)
            dv_max = np.abs(sp["dev"]).max(axis=0)
            top_cols = np.argsort(-np.maximum.reduce([tr_max, tb_max, dv_max]))[:6].tolist()
            rec["top_extreme_cols"] = [
                {
                    "col": int(c),
                    "train_max": round(float(tr_max[c]), 2),
                    "dev_max": round(float(dv_max[c]), 2),
                    "test_benign_max": round(float(tb_max[c]), 2),
                }
                for c in top_cols
            ]
            torii_details.append(rec)

    ds_agg = {}
    for ds, rows in sorted(by_ds.items()):
        ds_agg[ds] = {
            "n_devices": len(rows),
            "train_max_abs_max": round(max(r["splits"]["train"]["max_abs"] for r in rows), 2),
            "dev_mean_sq_mean": round(float(np.mean([r["splits"]["dev"]["mean_sq"] for r in rows])), 2),
            "cal_mean_sq_mean": round(float(np.mean([r["splits"]["cal"]["mean_sq"] for r in rows])), 2),
            "test_benign_mean_sq_mean": round(float(np.mean([r["splits"]["test_benign"]["mean_sq"] for r in rows])), 2),
            "test_attack_mean_sq_mean": round(float(np.mean([r["splits"]["test_attack"]["mean_sq"] for r in rows])), 2),
            "test_benign_frac_rows_gt_50": round(float(np.mean([r["splits"]["test_benign"]["frac_rows_gt_50"] for r in rows])), 4),
        }

    return {"scaler_stats": scaler_stats, "dataset_scale_summary": ds_agg, "medbiot9_devices": torii_details}


def run_p1_3_dev_sweep_and_test(manifest: List[dict], bundle: Dict[str, dict], trace: dict) -> dict:
    # Candidate grid (compact, focused around observed Pareto frontier)
    candidates = [
        ("baseline",        dict(cos_min=-0.20, clip_tau=2.0,  rel_tol=0.20, combined_rel_tol=0.20), 0.15, 0.22),
        ("t6_r05_q15",      dict(cos_min=-0.20, clip_tau=6.0,  rel_tol=0.05, combined_rel_tol=0.05), 0.15, 0.22),
        ("t10_r05_q15",     dict(cos_min=-0.20, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05), 0.15, 0.22),
        ("t10_r02_q15",     dict(cos_min=-0.20, clip_tau=10.0, rel_tol=0.02, combined_rel_tol=0.02), 0.15, 0.22),
        ("c-10_t6_r05_q15", dict(cos_min=-0.10, clip_tau=6.0,  rel_tol=0.05, combined_rel_tol=0.05), 0.15, 0.22),
        ("c-10_t10_r05_q15",dict(cos_min=-0.10, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05), 0.15, 0.22),
        ("c-10_t10_r05_q19",dict(cos_min=-0.10, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05), 0.19, 0.24),
        ("c-10_t10_r05_q22",dict(cos_min=-0.10, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05), 0.22, 0.27),
        ("c-10_t10_r02_q15",dict(cos_min=-0.10, clip_tau=10.0, rel_tol=0.02, combined_rel_tol=0.02), 0.15, 0.22),
        ("c00_t10_r05_q15", dict(cos_min=0.00,  clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05), 0.15, 0.22),
        ("c00_t10_r05_q19", dict(cos_min=0.00,  clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05), 0.19, 0.24),
        ("c00_t10_r05_q22", dict(cos_min=0.00,  clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05), 0.22, 0.27),
        ("c00_t6_r05_q19",  dict(cos_min=0.00,  clip_tau=6.0,  rel_tol=0.05, combined_rel_tol=0.05), 0.19, 0.24),
        ("c00_t2_r05_q19",  dict(cos_min=0.00,  clip_tau=2.0,  rel_tol=0.05, combined_rel_tol=0.05), 0.19, 0.24),
    ]

    attacks = ("sign_flip", "alie", "collusion_borderline")
    dev_table: List[dict] = []
    baseline_dev_mse: float | None = None

    print("=== P1.3 Step A: Strictly dev-only sweep (test labels NOT inspected) ===", flush=True)
    for name, dkw, qe, qx in candidates:
        dcfg = DefenseConfig(**dkw)
        per_atk = {}
        for atk in attacks:
            r = run_50dev_experiment(
                manifest, bundle, trace, rounds=6,
                defense_cfg=dcfg, attack_type=atk, attacker_ratio=0.30,
                quarantine_enter=qe, quarantine_exit=qx,
            )
            # STRICTLY store ONLY dev-split and defense-decision fields
            per_atk[atk] = {
                "dev_mse": round(float(r["overall"]["dev_mse"]), 4),
                "honest_accept_rate": float(r["honest_accept_rate"]),
                "attacker_reject_rate": float(r["attacker_reject_rate"]),
                "combined_rejected": int(r["combined_rejected"]),
            }
        mean_dev_mse = round(float(np.mean([per_atk[a]["dev_mse"] for a in attacks])), 4)
        mean_hon = round(float(np.mean([per_atk[a]["honest_accept_rate"] for a in attacks])), 4)
        mean_rej = round(float(np.mean([per_atk[a]["attacker_reject_rate"] for a in attacks])), 4)
        if name == "baseline":
            baseline_dev_mse = mean_dev_mse
        row = {
            "name": name,
            "defense_cfg": dkw,
            "quarantine_enter": qe,
            "quarantine_exit": qx,
            "mean_dev_mse": mean_dev_mse,
            "mean_honest_accept_rate": mean_hon,
            "mean_attacker_reject_rate": mean_rej,
            "per_attack_dev": per_atk,
        }
        dev_table.append(row)
        print(
            f"  {name:17s} | dev={mean_dev_mse:6.2f} | hon={mean_hon:.3f} | "
            f"rej(sf/al/co)={per_atk['sign_flip']['attacker_reject_rate']:.3f}/"
            f"{per_atk['alie']['attacker_reject_rate']:.3f}/"
            f"{per_atk['collusion_borderline']['attacker_reject_rate']:.3f} (avg={mean_rej:.3f})",
            flush=True,
        )

    assert baseline_dev_mse is not None
    eligible = [
        row for row in dev_table
        if row["mean_dev_mse"] <= 1.02 * baseline_dev_mse and row["mean_honest_accept_rate"] >= 0.18
    ]
    if not eligible:
        eligible = [row for row in dev_table if row["mean_honest_accept_rate"] >= 0.15] or dev_table
    winner = max(eligible, key=lambda r: (r["mean_attacker_reject_rate"], -r["mean_dev_mse"]))
    print(f"--> DEV-SELECTED WINNER: {winner['name']} (avg_rej={winner['mean_attacker_reject_rate']:.4f}, hon={winner['mean_honest_accept_rate']:.4f}, dev_mse={winner['mean_dev_mse']:.4f})", flush=True)

    # ONE-SHOT held-out test evaluation comparing baseline vs dev-selected winner
    print("=== P1.3 Step B: Single held-out test evaluation (baseline vs dev_winner) ===", flush=True)
    heldout: List[dict] = []
    for label, row in [("baseline", dev_table[0]), ("dev_winner", winner)]:
        dcfg = DefenseConfig(**row["defense_cfg"])
        for atk, ratio in [("none", 0.0), ("sign_flip", 0.30), ("alie", 0.30), ("collusion_borderline", 0.30)]:
            r = run_50dev_experiment(
                manifest, bundle, trace, rounds=6,
                defense_cfg=dcfg, attack_type=atk, attacker_ratio=ratio,
                quarantine_enter=row["quarantine_enter"], quarantine_exit=row["quarantine_exit"],
            )
            non_torii_ds = [v for k, v in r["by_dataset"].items() if k != "medbiot9"]
            # Weighted average across the 45 non-Torii devices
            tot_c = sum(v["count"] for v in non_torii_ds)
            non_torii = {
                "count": tot_c,
                "test_benign_mse": round(sum(v["test_benign_mse"] * v["count"] for v in non_torii_ds) / tot_c, 6),
                "fpr": round(sum(v["fpr"] * v["count"] for v in non_torii_ds) / tot_c, 6),
                "tpr": round(sum(v["tpr"] * v["count"] for v in non_torii_ds) / tot_c, 6),
                "auroc": round(sum(v["auroc"] * v["count"] for v in non_torii_ds) / tot_c, 6),
            }
            rec = {
                "config_label": label,
                "config_name": row["name"],
                "attack_type": atk,
                "attacker_ratio": ratio,
                "honest_accept_rate": r["honest_accept_rate"],
                "attacker_reject_rate": r["attacker_reject_rate"],
                "combined_rejected": r["combined_rejected"],
                "overall": r["overall"],
                "honest_overall": r["honest_overall"],
                "non_medbiot9_45": non_torii,
                "medbiot9_5": r["by_dataset"]["medbiot9"],
            }
            heldout.append(rec)
            print(
                f"  [{label:10s}] {atk:20s} r={ratio:.2f} | mse={r['overall']['test_benign_mse']:6.2f} "
                f"hon_mse={r['honest_overall']['test_benign_mse']:6.2f} "
                f"tpr={r['overall']['tpr']:.4f} fpr={r['overall']['fpr']:.4f} auroc={r['overall']['auroc']:.4f} "
                f"atk_rej={r['attacker_reject_rate']}",
                flush=True,
            )

    return {
        "baseline_dev_mse": baseline_dev_mse,
        "dev_sweep": dev_table,
        "winner": winner,
        "heldout_test": heldout,
    }


def main() -> int:
    t0 = time.perf_counter()
    data_root = Path(os.environ.get("FLIOT_DATA_DIR", "/mnt/d/fliot_data/processed"))
    out_dir = ROOT / "results" / "p1_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest, bundle = load_50_heterogeneous_fleet(data_root, max_train=600, max_eval=400, max_eval_attacks=500)
    trace = make_trace_50(
        777, n=50, rounds=6,
        cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03},
        p_wake_per_device=[float(m["p_wake"]) for m in manifest],
    )

    print("=== P1.2: medbiot9 (Torii) Scale Anomaly Analysis ===", flush=True)
    p1_2 = run_p1_2_torii_analysis(data_root, manifest, bundle)
    print(json.dumps(p1_2["scaler_stats"], indent=2), flush=True)
    print(json.dumps(p1_2["dataset_scale_summary"], indent=2), flush=True)

    p1_3 = run_p1_3_dev_sweep_and_test(manifest, bundle, trace)
    w = p1_3["winner"]

    print("=== P1.1: Live 50-Process HTTP Attack + Alarm Verification (sign_flip 30%) ===", flush=True)
    os.environ["FLIOT_DATA_DIR"] = str(data_root)
    live_res = run_live_50_processes(
        rounds=5,
        max_train=600,
        max_eval=400,
        max_eval_attacks=500,
        attack_type="sign_flip",
        attacker_ratio=0.30,
        attack_seed=200,
        defense_cfg=w["defense_cfg"],
        quarantine_enter=w["quarantine_enter"],
        quarantine_exit=w["quarantine_exit"],
        run_alarm=True,
        alarm_k=3,
    )
    print(
        f"  live_50_http sign_flip_30: healthy={live_res['healthy_workers']}/50 "
        f"wall={live_res['wall_sec']}s rss_mean={live_res['rss_mb_mean']}MB "
        f"hon_acc={live_res['honest_accept_rate']} atk_rej={live_res['attacker_reject_rate']} "
        f"auroc={live_res['overall']['auroc']:.4f} mean_q={live_res['mean_quarantined_per_device']}",
        flush=True,
    )
    print("  alarm_summary:", json.dumps(live_res["alarm_summary"]), flush=True)

    summary = {
        "wall_sec_total": round(time.perf_counter() - t0, 2),
        "p1_2_torii_analysis": p1_2,
        "p1_3_dev_optimization": p1_3,
        "p1_1_live_50proc_sign_flip_30": {k: v for k, v in live_res.items() if k != "per_device"},
    }
    out_path = out_dir / "p1_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    print(f"Saved: {out_path} ({summary['wall_sec_total']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
