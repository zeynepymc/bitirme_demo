"""False rejection & non-IID trust balance analysis across Clean, Sign-Flip, ALIE, Sleeper, and Collusion."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from iot50.defense import DefenseConfig
from iot50.hetero_data import apply_device_train_robust_norm, load_50_heterogeneous_fleet
from iot50.net_trace import make_trace_50
from iot50.simulator import run_50dev_experiment

PROFILES = [
    ("baseline_loose", DefenseConfig(cos_min=-0.20, clip_tau=2.0, rel_tol=0.20, combined_rel_tol=0.20, use_soft_noniid_evidence=False), 0.15, 0.22),
    ("hard_dev_winner", DefenseConfig(cos_min=0.00, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05, use_soft_noniid_evidence=False), 0.22, 0.27),
    ("soft_noniid_trust", DefenseConfig(cos_min=0.00, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05, use_soft_noniid_evidence=True, soft_rel_tol=0.35, soft_cos_hostile=-0.20, mild_reject_evidence=0.48), 0.22, 0.27),
]

SCENARIOS = [
    ("clean", "none", 0.0),
    ("sign_flip_30", "sign_flip", 0.30),
    ("alie_30", "alie", 0.30),
    ("sleeper_30", "sleeper", 0.30),
    ("collusion_30", "collusion_borderline", 0.30),
]


def main() -> None:
    t0 = time.perf_counter()
    manifest, raw_bundle = load_50_heterogeneous_fleet(max_train=600, max_eval=400, max_eval_attacks=500)
    norm_bundle = apply_device_train_robust_norm(manifest, raw_bundle, mode="device_robust_asinh", iqr_floor=1.0)
    rounds = 8
    pw_list = [float(m["p_wake"]) for m in manifest]
    trace_doc = make_trace_50(777, n=50, rounds=rounds, cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03}, p_wake_per_device=pw_list)

    results = []
    for pname, dcfg, qe, qx in PROFILES:
        for sname, atype, ratio in SCENARIOS:
            r = run_50dev_experiment(
                manifest, norm_bundle, trace_doc, rounds=rounds,
                mask_type="erk_like", error_feedback=True,
                defense_cfg=dcfg, quarantine_enter=qe, quarantine_exit=qx,
                attack_type=atype, attacker_ratio=ratio,
                sleeper_activate_round=3, record_round_history=True,
            )
            last_rh = r["round_history"][-1]
            rec = {
                "profile": pname,
                "scenario": sname,
                "test_benign_mse": r["overall"]["test_benign_mse"],
                "auroc": r["overall"]["auroc"],
                "tpr": r["overall"]["tpr"],
                "fpr": r["overall"]["fpr"],
                "honest_accept_rate": r["honest_accept_rate"],
                "attacker_reject_rate": r["attacker_reject_rate"],
                "mean_quarantined_honest": last_rh["mean_quarantined_honest"],
                "mean_quarantined_attackers": last_rh["mean_quarantined_attackers"],
                "honest_mean_trust": last_rh["honest_mean_trust"],
                "attacker_mean_trust": last_rh["attacker_mean_trust"],
            }
            results.append(rec)
            print(f"{pname:18s} | {sname:13s} | hon_acc={rec['honest_accept_rate']} | q_hon={rec['mean_quarantined_honest']:5.2f} | q_atk={rec['mean_quarantined_attackers']:5.2f} | atk_rej={rec['attacker_reject_rate']} | AUROC={rec['auroc']:.4f}")

    out_json = ROOT / "docs" / "demo_data" / "false_rejection_analysis.json"
    out_json.write_text(json.dumps({"norm": "device_robust_asinh", "rounds": rounds, "wall_sec": round(time.perf_counter() - t0, 2), "rows": results}, indent=2), encoding="utf-8")

    md = [
        "# False Rejection (Haksız Red / Karantina) ve Güven Dengeleme Analizi",
        "",
        "**Ortam:** `50` heterojen cihaz, `device_robust_asinh` (yalnız `train`), `ERK-like 10K` + `int8` + EF (`26,47×`), `8` tur.  ",
        "**Mekanizma (`soft_noniid_trust`):** Hafif non-IID yön/kayıp farkı olan komşular yine birleştirmeye alınmaz (`accepted=False`), ancak düşmanca (`cos < -0.20` veya `rel_delta > 0.35`) saldırılardan ayrılarak hafif kanıt (`0.48`) alır — böylece dürüst komşuların topluca karantinaya düşmesi önlenir (`SRS-ICI-02` tam korunur).",
        "",
        "| Profil | Senaryo | `MSE` | `AUROC` | `TPR` | Dürüst Kabul | **Ort. Dürüst Karantina** | Ort. Saldırgan Karantina | Saldırgan Red | Dürüst Güven | Saldırgan Güven |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        ar = "—" if r["attacker_reject_rate"] is None else f"%{r['attacker_reject_rate']*100:.1f}"
        at = "—" if r["attacker_mean_trust"] is None else f"{r['attacker_mean_trust']:.3f}"
        md.append(
            f"| `{r['profile']}` | `{r['scenario']}` | `{r['test_benign_mse']:.4f}` | `%{r['auroc']*100:.2f}` | `%{r['tpr']*100:.2f}` | "
            f"`%{r['honest_accept_rate']*100:.1f}` | **`{r['mean_quarantined_honest']:.2f}`** | `{r['mean_quarantined_attackers']:.2f}` | "
            f"`{ar}` | `{r['honest_mean_trust']:.3f}` | `{at}` |"
        )
    (ROOT / "docs" / "FALSE_REJECTION_RAPORU.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and docs/FALSE_REJECTION_RAPORU.md")


if __name__ == "__main__":
    main()
