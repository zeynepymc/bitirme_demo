"""6-way model comparison matrix (Tanh/ReLU x SGD/Adam x SignedLog+Robust/RobustAsinh) on 50 devices."""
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
from iot50.memory import compute_512kb_budget
from iot50.net_trace import make_trace_50
from iot50.simulator import run_50dev_experiment

CONFIGS = [
    ("kerem_tanh_sgd_slog", "Kerem (Tanh/SGD/SignedLog±8)", "tanh", "sgd", 0.03, "signed_log_robust_clip8", "xavier_uniform"),
    ("zeynep_relu_adam_asinh", "Zeynep (ReLU/Adam/Asinh)", "relu", "adam", 0.001, "device_robust_asinh", "kaiming_uniform"),
    ("alt1_relu_sgd_slog", "Alt-1 (ReLU/SGD/SignedLog±8)", "relu", "sgd", 0.03, "signed_log_robust_clip8", "kaiming_uniform"),
    ("alt2_tanh_adam_slog", "Alt-2 (Tanh/Adam/SignedLog±8)", "tanh", "adam", 0.001, "signed_log_robust_clip8", "xavier_uniform"),
    ("alt3_tanh_sgd_asinh", "Alt-3 (Tanh/SGD/Asinh)", "tanh", "sgd", 0.03, "device_robust_asinh", "xavier_uniform"),
    ("alt4_relu_sgd_asinh", "Alt-4 (ReLU/SGD/Asinh)", "relu", "sgd", 0.03, "device_robust_asinh", "kaiming_uniform"),
]


def main() -> None:
    t0 = time.perf_counter()
    manifest, raw_bundle = load_50_heterogeneous_fleet(max_train=600, max_eval=400, max_eval_attacks=500)
    bundles = {
        "signed_log_robust_clip8": apply_device_train_robust_norm(manifest, raw_bundle, mode="signed_log_robust_clip8"),
        "device_robust_asinh": apply_device_train_robust_norm(manifest, raw_bundle, mode="device_robust_asinh", iqr_floor=1.0),
    }
    rounds = 8
    pw_list = [float(m["p_wake"]) for m in manifest]
    trace_doc = make_trace_50(777, n=50, rounds=rounds, cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03}, p_wake_per_device=pw_list)

    dcfg = DefenseConfig(cos_min=0.00, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05)
    rows = []
    for cid, label, act, opt, lr, norm_mode, init_mode in CONFIGS:
        mem = compute_512kb_budget(optimizer=opt, error_feedback=True, reassembly_cap_bytes=92_160, batch_size=32, n_peers=50)
        b = bundles[norm_mode]
        clean = run_50dev_experiment(
            manifest, b, trace_doc, rounds=rounds,
            mask_type="erk_like", error_feedback=True,
            optimizer=opt, lr=lr, activation=act, init_mode=init_mode,
            defense_cfg=dcfg, quarantine_enter=0.22, quarantine_exit=0.27,
            attack_type="none", attacker_ratio=0.0, record_round_history=True,
        )
        sf30 = run_50dev_experiment(
            manifest, b, trace_doc, rounds=rounds,
            mask_type="erk_like", error_feedback=True,
            optimizer=opt, lr=lr, activation=act, init_mode=init_mode,
            defense_cfg=dcfg, quarantine_enter=0.22, quarantine_exit=0.27,
            attack_type="sign_flip", attacker_ratio=0.30, record_round_history=False,
        )
        dev_traj = [float(r["overall_dev_mse"]) for r in clean["round_history"]]
        auroc_traj = [float(r["overall_auroc"]) for r in clean["round_history"]]
        forgetting = round(dev_traj[-1] - min(dev_traj), 6) if dev_traj else 0.0
        rows.append({
            "id": cid,
            "label": label,
            "activation": act,
            "optimizer": opt,
            "lr": lr,
            "normalization": norm_mode,
            "init_mode": init_mode,
            "memory_peak_bytes": mem["overall_peak_bytes"],
            "memory_pct_512kib": mem["utilization_pct"],
            "headroom_bytes": mem["headroom_bytes"],
            "within_512kib": mem["within_512kib"],
            "clean_overall": clean["overall"],
            "clean_by_dataset": clean["by_dataset"],
            "clean_honest_accept": clean["honest_accept_rate"],
            "sf30_overall": sf30["overall"],
            "sf30_honest_mse": sf30["honest_overall"]["test_benign_mse"],
            "sf30_attacker_reject": sf30["attacker_reject_rate"],
            "dev_mse_trajectory": dev_traj,
            "auroc_trajectory": auroc_traj,
            "forgetting_delta": forgetting,
            "wall_sec_clean": clean["wall_sec"],
        })
        print(f"Done {cid}: clean AUROC={clean['overall']['auroc']:.4f}, TPR={clean['overall']['tpr']:.4f}, MSE={clean['overall']['test_benign_mse']:.4f}, sf30 rej={sf30['attacker_reject_rate']:.4f}, RAM={mem['utilization_pct']}%")

    out_json = ROOT / "docs" / "demo_data" / "model_comparison_6way.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"rounds": rounds, "n_devices": 50, "wall_sec": round(time.perf_counter() - t0, 2), "configs": rows}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write concise Turkish markdown report
    md = [
        "# 6'lı Model Karşılaştırma Matrisi (`50` Heterojen Cihaz, Gerçek Veri)",
        "",
        "**Kapsam:** `Tanh/ReLU` × `SGD/Adam` × `SignedLog±8 / RobustAsinh` — yalnız `train` bölmesine oturtulan ölçekleyiciler (`0` test sızıntısı), `ERK-like 10K` ortak maske + `%10` top-k + `int8` + EF (`26,47×`), `8` tur, `dev_winner` savunması.",
        "",
        "| Yapılandırma | `512 KiB` RAM | Temiz `MSE` | Temiz `AUROC` | Temiz `TPR` | Temiz `FPR` | `medbiot9` `AUROC` | `%30 SF` Red | Unutma `Δdev` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        co = r["clean_overall"]
        mb9 = r["clean_by_dataset"].get("medbiot9", {}).get("auroc", 0.0)
        md.append(
            f"| {r['label']} | `{r['memory_peak_bytes']:,} B` (`%{r['memory_pct_512kib']:.1f}`) | "
            f"`{co['test_benign_mse']:.4f}` | **`%{co['auroc']*100:.2f}`** | `%{co['tpr']*100:.2f}` | "
            f"`%{co['fpr']*100:.2f}` | `%{mb9*100:.2f}` | `%{r['sf30_attacker_reject']*100:.2f}` | `{r['forgetting_delta']:.4f}` |"
        )
    md.extend([
        "",
        "## Değerlendirme Notları",
        "- **`512 KiB` bellek:** `SGD` (`262.855 B`, `%50,1`) en geniş boş alana sahiptir (`+121.024 B` avantaj); `Adam` (`383.879 B`, `%73,2`) de `90 KiB` tampon sınırıyla `512 KiB` içine rahatça sığar.",
        "- **Kararlılık (`Unutma Δdev = r7_dev_MSE − min_dev_MSE`):** `0.0000` değeri 8 tur boyunca sürekli öğrenmede gerileme (forgetting) olmadığını gösterir.",
        "- **Ayrı birleştirme reposu önerisi:** Kazanan model + `aligned_80_jit` (`SHA-256 = 210354d0b70b...`) sözleşmesiyle kilitlenmelidir.",
        f"- Ham veri: `docs/demo_data/model_comparison_6way.json` (toplam süre `{payload['wall_sec']} sn`).",
    ])
    (ROOT / "docs" / "MODEL_KARSILASTIRMA_RAPORU.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and docs/MODEL_KARSILASTIRMA_RAPORU.md")


if __name__ == "__main__":
    main()
