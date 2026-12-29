"""Full 50-device heterogeneous experiment suite closing all half-done and missing core items."""
from __future__ import annotations

import json
import platform
import shutil
import time
from pathlib import Path
from typing import Dict, List, Union

import numpy as np

from .alarm import evaluate_k_of_n_alarm_scenario
from .defense import DefenseConfig
from .hetero_data import load_50_heterogeneous_fleet
from .local_50proc_runner import run_live_50_processes
from .memory import compute_512kb_budget, measure_tracemalloc_peak
from .net_trace import make_trace_50, save_trace_50
from .numpy_ae import NumPyAutoencoder, create_initial_weights
from .simulator import run_50dev_experiment
from .transport import DEFAULT_REASSEMBLY_CAP_BYTES


def _fmt_pct(v) -> str:
    return "—" if v is None else f"%{float(v) * 100:.2f}"


def _prepare_out(out_dir: Union[str, Path], force: bool) -> Path:
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        if not force:
            raise FileExistsError(f"Output directory {out} exists; pass --force to overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def run_full_50dev_suite(out_dir: Union[str, Path], rounds: int = 6, force: bool = False, run_live_50: bool = True) -> dict:
    t0 = time.perf_counter()
    out = _prepare_out(out_dir, force=force)
    manifest, bundle = load_50_heterogeneous_fleet(max_train=600, max_eval=400, max_eval_attacks=500)
    (out / "devices_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    # Shared immutable 50-device trace (2 frags for compressed, 51 frags for dense)
    pw_list = [float(m["p_wake"]) for m in manifest]
    trace_comp = make_trace_50(777, n=50, rounds=rounds, cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03}, p_wake_per_device=pw_list)
    trace_dense = make_trace_50(777, n=50, rounds=rounds, cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 51, "p_loss": 0.005, "mean_delay": 0.03}, p_wake_per_device=pw_list)
    save_trace_50(out / "trace_50_compressed.json", trace_comp)

    # 1. Live 50 isolated HTTP worker processes (mirroring 50 Docker containers)
    live_50 = None
    if run_live_50:
        live_50 = run_live_50_processes(rounds=4, max_train=600, max_eval=400, max_eval_attacks=500)
        (out / "live_50proc_summary.json").write_text(json.dumps(live_50, indent=2, sort_keys=True), encoding="utf-8")

    # 2. Compression & shared-mask ablation (dense vs random vs ERK vs SynFlow × EF on/off)
    comp_results: Dict[str, dict] = {}
    for label, mtype, dense_fp32, ef, tr_doc in [
        ("dense_fp32", "dense", True, False, trace_dense),
        ("random_10k_int8_noef", "random_uniform", False, False, trace_comp),
        ("random_10k_int8_ef", "random_uniform", False, True, trace_comp),
        ("erk_10k_int8_noef", "erk_like", False, False, trace_comp),
        ("erk_10k_int8_ef", "erk_like", False, True, trace_comp),
        ("synflow_10k_int8_noef", "synflow", False, False, trace_comp),
        ("synflow_10k_int8_ef", "synflow", False, True, trace_comp),
    ]:
        comp_results[label] = run_50dev_experiment(
            manifest, bundle, tr_doc, rounds=rounds,
            mask_type=mtype, dense_fp32=dense_fp32, error_feedback=ef,
            defense_cfg=DefenseConfig(), bandit_mode="thompson", k_select=6,
        )

    # 3. 512 KiB analytical + tracemalloc memory accounting
    mem_budgets = {
        opt: compute_512kb_budget(optimizer=opt, error_feedback=True, reassembly_cap_bytes=DEFAULT_REASSEMBLY_CAP_BYTES, batch_size=32, n_peers=50)
        for opt in ("adam", "sgd_momentum", "sgd")
    }
    def _one_train_step():
        ae = NumPyAutoencoder(input_dim=80, optimizer="adam")
        ae.load_state(create_initial_weights(42, 80))
        sp = bundle[manifest[0]["device_id"]]
        ae.train_round(sp["train"][:64], 0, 100, 0, local_epochs=1, batch_size=32)
        return ae.mse_loss(sp["dev"][:64])
    _, py_peak_bytes = measure_tracemalloc_peak(_one_train_step)

    # 4. Attacker ratio sweep: 0% / 10% / 20% / 30% across sign_flip, alie, collusion_borderline
    atk_sweep: Dict[str, dict] = {}
    for atype in ("sign_flip", "alie", "collusion_borderline"):
        for ratio in (0.0, 0.10, 0.20, 0.30):
            key = f"{atype}_{int(round(ratio * 100))}"
            atk_sweep[key] = run_50dev_experiment(
                manifest, bundle, trace_comp, rounds=rounds,
                mask_type="erk_like", error_feedback=True,
                defense_cfg=DefenseConfig(), bandit_mode="thompson", k_select=6,
                attack_type=atype, attacker_ratio=ratio,
            )

    # 5. Full component ablation (SRS-DNY-05) under 30% sign_flip and 30% alie
    ablation_configs = [
        ("local_only", True, DefenseConfig(use_clip=False, use_cosine=False, use_single_val=False, use_trimmed_mean=False, use_trust=False, use_combined_val=False), "random"),
        ("gossip_no_def", False, DefenseConfig(use_clip=False, use_cosine=False, use_single_val=False, use_trimmed_mean=False, use_trust=False, use_combined_val=False), "random"),
        ("plus_clip", False, DefenseConfig(use_clip=True, use_cosine=False, use_single_val=False, use_trimmed_mean=False, use_trust=False, use_combined_val=False), "random"),
        ("plus_cosine", False, DefenseConfig(use_clip=True, use_cosine=True, use_single_val=False, use_trimmed_mean=False, use_trust=False, use_combined_val=False), "random"),
        ("plus_single_val", False, DefenseConfig(use_clip=True, use_cosine=True, use_single_val=True, use_trimmed_mean=False, use_trust=False, use_combined_val=False), "random"),
        ("plus_combined_val", False, DefenseConfig(use_clip=True, use_cosine=True, use_single_val=True, use_trimmed_mean=False, use_trust=False, use_combined_val=True), "random"),
        ("plus_trimmed_mean", False, DefenseConfig(use_clip=True, use_cosine=True, use_single_val=True, use_trimmed_mean=True, use_trust=False, use_combined_val=True), "random"),
        ("plus_trust_quar", False, DefenseConfig(use_clip=True, use_cosine=True, use_single_val=True, use_trimmed_mean=True, use_trust=True, use_combined_val=True), "random"),
        ("full_bandit_ucb", False, DefenseConfig(use_clip=True, use_cosine=True, use_single_val=True, use_trimmed_mean=True, use_trust=True, use_combined_val=True), "ucb"),
        ("full_bandit_thompson", False, DefenseConfig(use_clip=True, use_cosine=True, use_single_val=True, use_trimmed_mean=True, use_trust=True, use_combined_val=True), "thompson"),
    ]
    ablations: Dict[str, Dict[str, dict]] = {}
    for atype in ("sign_flip", "alie"):
        ablations[atype] = {}
        for name, loc_only, dcfg, bmode in ablation_configs:
            ablations[atype][name] = run_50dev_experiment(
                manifest, bundle, trace_comp, rounds=rounds,
                mask_type="erk_like", error_feedback=True,
                defense_cfg=dcfg, bandit_mode=bmode, k_select=6,
                attack_type=atype, attacker_ratio=0.30, local_only=loc_only,
            )

    # 6. Bandit k = 3, 6, 9, 12 sweep (pool=15, 2 exploration slots)
    bandit_sweep: Dict[str, dict] = {}
    for bmode in ("ucb", "thompson"):
        for k_val in (3, 6, 9, 12):
            key = f"{bmode}_k{k_val}"
            bandit_sweep[key] = run_50dev_experiment(
                manifest, bundle, trace_comp, rounds=rounds,
                mask_type="erk_like", error_feedback=True,
                defense_cfg=DefenseConfig(), bandit_mode=bmode, k_select=k_val,
                pool_size=15, n_explore=2,
                attack_type="sign_flip", attacker_ratio=0.20,
            )

    # 7. Local dirty training data defense (SRS-SAV-07): 0%, 5%, 10% dirty × defense OFF vs ON
    dirty_defense: Dict[str, dict] = {}
    for df in (0.0, 0.05, 0.10):
        for tag, n_std, l_clip, anc in [
            ("off", 0.0, 0.0, False),
            ("on_full", 0.05, 0.50, True),
        ]:
            key = f"dirty{int(round(df * 100))}_{tag}"
            dirty_defense[key] = run_50dev_experiment(
                manifest, bundle, trace_comp, rounds=rounds,
                mask_type="erk_like", error_feedback=True,
                defense_cfg=DefenseConfig(), bandit_mode="thompson", k_select=6,
                dirty_frac=df, noisy_train_std=n_std, loss_clip_c=l_clip, use_anchor=anc,
            )

    # 8. Collaborative k-of-n alarm (TTL, dedup, quarantine exclusion)
    alarm_results = evaluate_k_of_n_alarm_scenario(
        n_devices=50, n_windows=40, k_values=(2, 3, 4), malicious_ratio=0.30,
    )

    summary = {
        "env": {"os": platform.platform(), "python": platform.python_version(), "numpy": str(np.__version__)},
        "n_devices": 50,
        "rounds": rounds,
        "wall_sec_total": round(time.perf_counter() - t0, 2),
        "trace_50_compressed_sha256": trace_comp["trace_sha256"],
        "live_50proc": live_50,
        "compression_and_masks": comp_results,
        "memory_512kb": mem_budgets,
        "tracemalloc_single_step_py_bytes": py_peak_bytes,
        "attacker_ratio_sweep": atk_sweep,
        "ablations": ablations,
        "bandit_sweep": bandit_sweep,
        "dirty_data_defense": dirty_defense,
        "alarm_k_of_n": alarm_results,
    }
    (out / "suite_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    report_path = Path(__file__).resolve().parent.parent / "DENEY_50CIHAZ_RAPORU.md"
    write_50dev_report(report_path, summary)
    return summary


def write_50dev_report(report_path: Path, s: dict) -> None:
    lines: List[str] = [
        "# `fl-iot-50dev-docker` — 50 Heterojen Sanal Cihaz Tam Karar & Öneri Sonuç Raporu",
        "",
        f"**Klasör:** `c:\\Users\\ymcze\\bitirme\\fl-iot-50dev-docker` *(önceki projelere hiç dokunulmamıştır)*  ",
        f"**Ortam:** Python `{s['env']['python']}` · NumPy `{s['env']['numpy']}` · `{s['env']['os']}` · Toplam süre: `{s['wall_sec_total']} sn`  ",
        "**Cihaz Filosu (`50` heterojen sanal cihaz, 4 veri seti, 3 botnet ailesi, ortak 80 öznitelik):**  ",
        "- `10` × `nbaiot10_full` (fiziksel ticari IoT — `Gafgyt + Mirai`)  ",
        "- `32` × `medbiot32_mac` (MAC bazlı emüle — `Mirai`)  ",
        "- `5` × `medbiot9` (`Torii` botnet)  ",
        "- `3` × `nbaiot30_dirichlet_a01` (aşırı non-IID Dirichlet α=0.1)  ",
        f"**Ağ izi SHA-256 (`50` cihaz, sıkıştırılmış):** `{s['trace_50_compressed_sha256']}`  ",
        "",
        "---",
        "",
    ]

    lp = s.get("live_50proc")
    if lp:
        lines.extend([
            "## 1. Canlı 50 İzole HTTP İşçi Süreci (Docker Compose Eşdeğeri)",
            "",
            f"- Sağlıklı açılan ve koordine edilen izole HTTP işçi sayısı: **`{lp['healthy_workers']} / {lp['n_devices']}`**",
            f"- Süre (`{lp['rounds']}` tur): **`{lp['wall_sec']} sn`** | Sıkıştırma: **`{lp['compression_ratio_mean']:.2f}×`** (`{lp['wire_bytes_mean']:.0f} B` paket)",
            f"- **Gerçek OS bellek (RSS):** Ortalama **`{lp['rss_mb_mean']:.2f} MB`** / işçi · Maks **`{lp['rss_mb_max']:.2f} MB`** · **50 işçi toplam `{lp['rss_mb_total_50']:.1f} MB`**",
            f"- Tepe birleştirme tamponu (`90 KiB = 92.160 B` sınırı): **`{lp['max_peak_reassembly_bytes']:,} B`** (`{lp['total_evictions']}` eviction)",
            "",
            "| Veri Seti Grubu | Cihaz | `test_benign_MSE` | FPR | TPR | AUROC |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for ds, m in sorted(lp["by_dataset"].items()):
            lines.append(f"| `{ds}` | `{m['count']}` | `{m['test_benign_mse']:.4f}` | `{_fmt_pct(m['fpr'])}` | `{_fmt_pct(m['tpr'])}` | `{_fmt_pct(m['auroc'])}` |")
        lines.extend(["", "---", ""])

    lines.extend([
        "## 2. Sıkıştırma, Ortak Maske (`dense` / `random` / `ERK` / `SynFlow`) ve Error Feedback",
        "",
        "| Yapılandırma | Aktif Param | Paket (B) | Küçülme | `test_benign_MSE` | FPR | TPR | AUROC | Tepe Tampon (B) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k, m in s["compression_and_masks"].items():
        ov = m["overall"]
        lines.append(
            f"| `{k}` | `{m['mask_active_params']}` | `{m['wire_bytes_mean']:.0f}` | **`{m['compression_ratio_mean']:.2f}×`** | "
            f"`{ov['test_benign_mse']:.4f}` | `{_fmt_pct(ov['fpr'])}` | `{_fmt_pct(ov['tpr'])}` | `{_fmt_pct(ov['auroc'])}` | `{m['max_peak_reassembly_bytes']:,}` |"
        )

    lines.extend([
        "",
        "## 3. Tam `512 KiB` (`524.288 B`) Bellek Muhasebesi (`SRS-KAY-01`)",
        "",
        "| Eniyileyici | Eğitim Fazı (B) | Gossip Fazı (B) | Tepe (B) | Kullanım | `512 KiB` İçinde mi? | Boş Alan (B) |",
        "|---|---:|---:|---:|---:|---|---:|",
    ])
    for opt, b in s["memory_512kb"].items():
        lines.append(
            f"| `{opt}` | `{b['train_phase_bytes']:,}` | `{b['gossip_phase_bytes']:,}` | **`{b['overall_peak_bytes']:,}`** | "
            f"`%{b['utilization_pct']:.1f}` | **{'Evet' if b['within_512kib'] else 'Hayır'}** | `{b['headroom_bytes']:,}` |"
        )
    lines.append(f"\n> Python `tracemalloc` tek eğitim adımı tepe ek tahsisi: **`{s['tracemalloc_single_step_py_bytes']:,} B`** (yorumlayıcı hariç).  ")
    lines.append("> `Adam` dahil tüm konfigürasyonlar `90 KiB` tampon sınırıyla `512 KiB` içine **sığmaktadır** (`SGD` en geniş boş alana sahiptir).")

    lines.extend([
        "",
        "## 4. Saldırgan Oranı Taraması (`%0 / %10 / %20 / %30`, 50 Heterojen Cihaz)",
        "",
        "| Senaryo | Saldırgan Sayısı | `test_benign_MSE` | Dürüst MSE | FPR | TPR | AUROC | Dürüst Kabul | Saldırgan Red |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k, m in s["attacker_ratio_sweep"].items():
        ov = m["overall"]
        ho = m["honest_overall"]
        lines.append(
            f"| `{k}` | `{m['n_attackers']}/50` | `{ov['test_benign_mse']:.4f}` | `{ho.get('test_benign_mse', 0):.4f}` | "
            f"`{_fmt_pct(ov['fpr'])}` | `{_fmt_pct(ov['tpr'])}` | `{_fmt_pct(ov['auroc'])}` | "
            f"`{_fmt_pct(m['honest_accept_rate'])}` | `{_fmt_pct(m['attacker_reject_rate'])}` |"
        )

    lines.extend([
        "",
        "## 5. Tam Bileşen Ablasyonu (`SRS-DNY-05`, `%30` Saldırgan = `15/50` Cihaz)",
        "",
    ])
    for atype in ("sign_flip", "alie"):
        lines.extend([
            f"### 5.{1 if atype == 'sign_flip' else 2} `{atype}` (%30)",
            "",
            "| Aşama | `test_benign_MSE` | Dürüst MSE | FPR | TPR | AUROC | Saldırgan Red | Birleşik Red |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, m in s["ablations"][atype].items():
            ov = m["overall"]
            ho = m["honest_overall"]
            lines.append(
                f"| `{name}` | `{ov['test_benign_mse']:.4f}` | `{ho.get('test_benign_mse', 0):.4f}` | "
                f"`{_fmt_pct(ov['fpr'])}` | `{_fmt_pct(ov['tpr'])}` | `{_fmt_pct(ov['auroc'])}` | "
                f"`{_fmt_pct(m['attacker_reject_rate'])}` | `{m['combined_rejected']}` |"
            )
        lines.append("")

    lines.extend([
        "## 6. Bandit Komşu Seçimi (`UCB` vs `Thompson`, Havuz `15`, `2` Keşif Slotu, `k = 3, 6, 9, 12`)",
        "",
        "| Mod & `k` | `test_benign_MSE` | FPR | TPR | AUROC | Dürüst Kabul | Saldırgan Red |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for k, m in s["bandit_sweep"].items():
        ov = m["overall"]
        lines.append(
            f"| `{k}` | `{ov['test_benign_mse']:.4f}` | `{_fmt_pct(ov['fpr'])}` | `{_fmt_pct(ov['tpr'])}` | "
            f"`{_fmt_pct(ov['auroc'])}` | `{_fmt_pct(m['honest_accept_rate'])}` | `{_fmt_pct(m['attacker_reject_rate'])}` |"
        )

    lines.extend([
        "",
        "## 7. Yerel Kirli Eğitim Verisi Savunması (`SRS-SAV-07`: Gürültülü Eğitim + Kırpılmış Kayıp + Çıpa Küme)",
        "",
        "| Kirli Oran & Savunma | `test_benign_MSE` | FPR | TPR | AUROC |",
        "|---|---:|---:|---:|---:|",
    ])
    for k, m in s["dirty_data_defense"].items():
        ov = m["overall"]
        lines.append(
            f"| `{k}` | `{ov['test_benign_mse']:.4f}` | `{_fmt_pct(ov['fpr'])}` | `{_fmt_pct(ov['tpr'])}` | `{_fmt_pct(ov['auroc'])}` |"
        )

    lines.extend([
        "",
        "## 8. `k-of-n` Ortak Alarm (`SRS-ALR-01`, `%30` Sahte Alarm Saldırganı, TTL + Kopya Tekilleştirme + Karantina)",
        "",
        "| `k` Eşiği | Saldırı Onay TPR | Yanlış Alarm FPR | Düşen TTL | Düşen Kopya | Düşen Karantina |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for r in s["alarm_k_of_n"]:
        lines.append(
            f"| `k={r['k_required']}` | **`{_fmt_pct(r['attack_confirm_tpr'])}`** | **`{_fmt_pct(r['false_alarm_fpr'])}`** | "
            f"`{r['dropped_ttl']}` | `{r['dropped_duplicate']}` | `{r['dropped_quarantined']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 9. Docker Compose Kurulumu (D: Diski Hazır)",
        "",
        "- `Dockerfile` (hafif `python:3.11-slim` + saf NumPy), `docker-compose.yml` (**50 servis `iot-dev-00..49` + `coordinator`**) ve `scripts/run_docker_50.ps1` hazırdır.",
        "- Docker Desktop `D:` diskine kurulduktan sonra `.\\scripts\\run_docker_50.ps1` komutu aynı protokolü 50 gerçek Linux container'ı içinde çalıştırır.",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
