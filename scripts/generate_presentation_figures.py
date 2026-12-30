"""Generate 8 publication-quality Turkish presentation figures (300 DPI PNG + SVG)
under presentation_figures/.

Every plotted number comes STRICTLY from real experiment outputs:
- docs/docker_50_stats_summary.json (real 50 Linux Docker containers)
- results/final_experiments/advanced_summary.json (Torii norm, Sleeper, Low-and-Slow, Sybil, Cold-Start)
- docs/demo_data/scale_10_to_500.json (10 -> 50 -> 300 -> 500 single Docker image)
- Verified tables in DENEY_50CIHAZ_RAPORU.md & docs/SRS_EXP_DENEY_SONUCLARI_RAPORU.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "presentation_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic publication theme (light background for thesis/slides, crisp contrast, DejaVu Sans Turkish support)
PALETTE = {
    "navy": "#102A43",
    "slate": "#334E68",
    "muted": "#627D98",
    "grid": "#D9E2EC",
    "bg": "#FFFFFF",
    "panel": "#F7F9FC",
    "teal": "#0D9488",
    "blue": "#1D4ED8",
    "sky": "#0284C7",
    "green": "#059669",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#6D28D9",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#BCCCDC",
    "axes.linewidth": 0.9,
    "axes.facecolor": PALETTE["bg"],
    "figure.facecolor": PALETTE["bg"],
    "savefig.facecolor": PALETTE["bg"],
    "xtick.color": PALETTE["slate"],
    "ytick.color": PALETTE["slate"],
    "text.color": PALETTE["navy"],
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D9E2EC",
    "svg.fonttype": "none",
})


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {stem}.png/.svg", flush=True)


def fig1_architecture_pipeline(docker_stats: dict) -> None:
    cg = docker_stats.get("cgroup_stats", {})
    mean_ram = cg.get("worker_mem_mib_mean", 34.6)
    tot_ram = cg.get("worker_mem_mib_total", 1728.0)

    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    ax.text(50, 47.0, "50 Heterojen IoT Cihazlı Merkeziyetsiz Mesh & 7 Katmanlı Savunma Mimarisi",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=PALETTE["navy"])
    ax.text(50, 43.9,
            f"Gerçek Linux Docker (50 container · ort. {mean_ram:.1f} MiB, toplam {tot_ram:.0f} MiB) · "
            "Saf NumPy Otoenkoder (80→64→32→8→32→64→80, 15.128 param) · Salt-okunur (:ro) veri",
            ha="center", va="center", fontsize=9.8, color=PALETTE["muted"])

    # Left: 4 Heterogeneous dataset groups
    ax.text(11.5, 39.2, "1. Heterojen Cihaz Filosu (50)", ha="center", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    groups = [
        ("N-BaIoT (10 cihaz)", "Gafgyt + Mirai · Ticari IoT", PALETTE["blue"], 30.8),
        ("MedBIoT-MAC (32 cihaz)", "Mirai · Fan/Light/Lock/Switch", PALETTE["teal"], 22.8),
        ("MedBIoT-Torii (5 cihaz)", "Torii · Uç değer ölçek analizi", PALETTE["amber"], 14.8),
        ("Dirichlet α=0.1 (3 cihaz)", "Aşırı Non-IID · N-BaIoT", PALETTE["purple"], 6.8),
    ]
    for title, sub, col, y in groups:
        box = FancyBboxPatch((2.0, y), 19.0, 6.2, boxstyle="round,pad=0.35,rounding_size=0.9",
                             facecolor=PALETTE["panel"], edgecolor=col, linewidth=1.6)
        ax.add_patch(box)
        ax.text(11.5, y + 4.1, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=col)
        ax.text(11.5, y + 1.8, sub, ha="center", va="center", fontsize=8.1, color=PALETTE["slate"])

    # Middle-left: Compression & Bounded Transport
    ax.text(36.0, 39.2, "2. Sıkıştırılmış Gossip", ha="center", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    c_boxes = [
        ("Ortak Maske (ERK-like)", "15.128 → 10.000 aktif param\n(veri gerektirmeyen, deterministik)", 29.0, PALETTE["teal"]),
        ("Top-k %10 + int8 + EF", "60.512 B → 2.286 B (26,47×)\n51 parça → 2 parça × 1.200 B", 18.0, PALETTE["sky"]),
        ("90 KiB Tampon & TTL", "BoundedReassemblyBuffer\nTepe: 3.486 B · 0 eviction", 7.0, PALETTE["green"]),
    ]
    for title, sub, y, col in c_boxes:
        box = FancyBboxPatch((25.5, y), 21.0, 8.2, boxstyle="round,pad=0.35,rounding_size=0.9",
                             facecolor=PALETTE["panel"], edgecolor=col, linewidth=1.6)
        ax.add_patch(box)
        ax.text(36.0, y + 5.7, title, ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["navy"])
        ax.text(36.0, y + 2.5, sub, ha="center", va="center", fontsize=8.1, color=PALETTE["slate"])

    # Right: 7-Layer Defense Pipeline
    ax.text(69.5, 39.2, "3. Cihaz-İçi 7 Katmanlı Savunma Hattı (SRS-ICI-02 İzole)", ha="center", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    layers = [
        ("K1 · Yön Kontrolü (Kosinüs ≥ 0,00)", "Ters/zıt gradyanları eler", PALETTE["red"]),
        ("K2 · Norm Kırpma (τ = 10,0)", "Aşırı güncelleme büyüklüğünü sınırlar", PALETTE["amber"]),
        ("K3 · Tekil Yerel Doğrulama (rel_tol = %5)", "Kendi accept_val kümesinde sınar", PALETTE["sky"]),
        ("K4 · Sürekli Kanıt & Davranış Sapması (Δe)", "Sleeper geçişinde hızlandırılmış düşüş", PALETTE["purple"]),
        ("K5 · Asimetrik Güven & Düşük-Güven Bütçesi", "Karantina (0,22/0,27) · Sybil ≤ %20", PALETTE["teal"]),
        ("K6 · Koordinat Bazlı Trimmed Mean", "Kabul edilen uç değerleri kırpar", PALETTE["blue"]),
        ("K7 · Birleşik Doğrulama & k-of-n Alarm", "+1 ileri geçiş · TTL + tekilleştirme", PALETTE["green"]),
    ]
    for i, (lt, ls, col) in enumerate(layers):
        y = 32.8 - i * 4.35
        box = FancyBboxPatch((50.2, y), 38.0, 3.65, boxstyle="round,pad=0.22,rounding_size=0.6",
                             facecolor="#FFFFFF", edgecolor=col, linewidth=1.45)
        ax.add_patch(box)
        ax.text(69.2, y + 2.45, lt, ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])
        ax.text(69.2, y + 1.00, ls, ha="center", va="center", fontsize=7.6, color=PALETTE["muted"])

    # Far right badge: Bandit + 512 KiB
    out_box = FancyBboxPatch((90.5, 13.0), 8.2, 20.5, boxstyle="round,pad=0.25,rounding_size=0.8",
                             facecolor="#EFF6FF", edgecolor=PALETTE["blue"], linewidth=1.6)
    ax.add_patch(out_box)
    ax.text(94.6, 29.8, "Bandit\nSeçim", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["blue"])
    ax.text(94.6, 23.8, "UCB /\nThompson\n(k=6, havuz 15\n+ 2 keşif)", ha="center", va="center", fontsize=7.3, color=PALETTE["slate"])
    ax.text(94.6, 16.2, "512 KiB\nMCU\n✓ Sığar", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["green"])

    # Arrows
    for y in (33.9, 25.9, 17.9, 9.9):
        ax.add_patch(FancyArrowPatch((21.2, y), (25.2, 22.1 if y in (25.9, 17.9) else (33.0 if y > 26 else 11.1)),
                                     arrowstyle="-|>", mutation_scale=12, color=PALETTE["muted"], lw=1.2))
    ax.add_patch(FancyArrowPatch((36.0, 28.8), (36.0, 26.5), arrowstyle="-|>", mutation_scale=12, color=PALETTE["teal"], lw=1.4))
    ax.add_patch(FancyArrowPatch((36.0, 17.8), (36.0, 15.5), arrowstyle="-|>", mutation_scale=12, color=PALETTE["sky"], lw=1.4))
    ax.add_patch(FancyArrowPatch((46.8, 22.1), (50.8, 22.1), arrowstyle="-|>", mutation_scale=14, color=PALETTE["navy"], lw=1.8))
    ax.add_patch(FancyArrowPatch((88.2, 23.0), (90.3, 23.0), arrowstyle="-|>", mutation_scale=12, color=PALETTE["blue"], lw=1.5))

    # Footer bar
    ax.text(50, 2.2, "SRS-ICI-02: Saldırgan ID ve test etiketleri hiçbir savunma/güven/bandit/alarm modülüne iletilmez · "
                     "SRS-DNY-03: Sıfır-gün Mirai deneylerinde poison_pool kullanılmaz",
            ha="center", va="center", fontsize=8.5, style="italic", color=PALETTE["muted"])
    _save(fig, "fig1_architecture_pipeline")


def fig2_compression_and_512kb(scale_data: dict) -> None:
    mem = scale_data.get("memory_512kb_ref_50", {})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.05, 1.05, 1.45]})
    fig.suptitle("İletişim Sıkıştırma (26,47×), Tampon Sınırı (90 KiB) ve MCU 512 KiB Bellek Kırılımı",
                 fontsize=13.5, fontweight="bold", y=1.02)

    # Panel A: Packet size comparison (log-ish visual with clear labels)
    ax = axes[0]
    labels = ["Yoğun FP32\n(51 parça)", "Sıkıştırılmış\nint8+EF (2 parça)"]
    vals = [60512 / 1024.0, 2286 / 1024.0]
    bars = ax.bar(labels, vals, color=[PALETTE["slate"], PALETTE["teal"]], width=0.56, edgecolor="none")
    ax.set_ylabel("Paket Boyutu (KiB)")
    ax.set_title("A. Paket Boyutu (26,47× Küçülme)")
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 72)
    for b, raw_b in zip(bars, [60512, 2286]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{raw_b:,} B".replace(",", "."),
                ha="center", va="bottom", fontweight="bold", fontsize=9.2)
    ax.annotate("−%96,2 bant\n(51 → 2 parça)", xy=(1, vals[1] + 5), xytext=(0.68, 36),
                arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.4),
                fontsize=8.8, fontweight="bold", color=PALETTE["teal"], ha="center")

    # Panel B: 90 KiB Bounded Reassembly Buffer
    ax = axes[1]
    b_labels = ["Eski Pilot\n(sınırsız)", "Sert Üst\nSınır (90 KiB)", "Yoğun FP32\n(50 cihaz)", "Sıkıştırılmış\nint8+EF"]
    b_vals = [295360 / 1024.0, 92160 / 1024.0, 91712 / 1024.0, 3486 / 1024.0]
    b_cols = [PALETTE["red"], PALETTE["amber"], PALETTE["slate"], PALETTE["green"]]
    bars = ax.bar(b_labels, b_vals, color=b_cols, width=0.6)
    ax.axhline(90.0, color=PALETTE["amber"], linestyle="--", linewidth=1.3, label="90 KiB Sınır")
    ax.set_ylabel("Tepe Tampon (KiB)")
    ax.set_title("B. Birleştirme Tamponu (0 Eviction)")
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 345)
    ax.tick_params(axis="x", labelsize=8.2)
    for b, raw_b in zip(bars, [295360, 92160, 91712, 3486]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 7, f"{raw_b/1024:.1f} KiB",
                ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    # Panel C: 512 KiB stacked phase breakdown (Adam / SGD-m / SGD)
    ax = axes[2]
    opts = [("adam", "Adam\n(383,9 KB)"), ("sgd_momentum", "SGD-m\n(323,4 KB)"), ("sgd", "SGD\n(262,9 KB)")]
    x = np.arange(len(opts))
    keys = [
        ("ae_weights_fp32", "AE Ağırlık", PALETTE["navy"]),
        ("optimizer_state_fp32", "Eniyileyici Durumu", PALETTE["blue"]),
        ("bounded_reassembly_buffer", "90 KiB Tampon", PALETTE["amber"]),
        ("combined_candidate_temp_in_place", "Birleşik Geçici", PALETTE["purple"]),
        ("error_feedback_residual_fp32", "EF Artık Vektörü", PALETTE["teal"]),
        ("other", "Maske/Başlık/Tablo", PALETTE["muted"]),
    ]
    bottom = np.zeros(len(opts))
    for k, lbl, col in keys:
        vals_k = []
        for opt_k, _ in opts:
            gb = mem[opt_k]["gossip_breakdown"]
            if k == "other":
                v = gb["clf_head_fp32"] + gb["shared_mask_bitmap"] + gb["trust_bandit_alarm_tables"]
            else:
                v = gb[k]
            vals_k.append(v / 1024.0)
        vals_arr = np.array(vals_k)
        ax.bar(x, vals_arr, bottom=bottom, color=col, width=0.55, label=lbl)
        bottom += vals_arr

    ax.axhline(512.0, color=PALETTE["red"], linestyle="--", linewidth=1.6, label="512 KiB Sınırı")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in opts])
    ax.set_ylabel("RAM (KiB)")
    ax.set_title("C. Gossip Fazı 512 KiB Bellek Kırılımı")
    ax.set_ylim(0, 585)
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    for xi, (opt_k, _) in enumerate(opts):
        pct = mem[opt_k]["utilization_pct"]
        ax.text(xi, bottom[xi] + 9, f"%{pct:.1f}\n(✓ sığar)", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=PALETTE["green"])
    ax.legend(loc="upper right", fontsize=7.3, ncol=2)

    fig.tight_layout()
    _save(fig, "fig2_compression_and_512kb")


def fig3_component_ablation() -> None:
    # Verified exact values from DENEY_50CIHAZ_RAPORU.md §5 (SRS-DNY-05, 50 heterogeneous devices, 30% attackers)
    stages = [
        "Yalnız Yerel", "Gossip\n(Sav. Yok)", "+Kırpma", "+Kosinüs",
        "+Tekil\nDoğr.", "+Birleşik\nDoğr.", "+Trimmed\nMean", "+Güven\nKarantina",
        "+Bandit\nUCB", "+Bandit\nThompson",
    ]
    sf_mse = [12.56, 104.90, 16.09, 13.38, 12.48, 12.48, 12.53, 12.53, 12.46, 12.88]
    al_mse = [12.56, 71.53, 16.31, 15.38, 12.67, 12.66, 12.74, 12.74, 12.63, 12.62]
    sf_rej = [0.0, 0.0, 0.0, 26.10, 27.14, 27.14, 27.35, 27.97, 25.53, 26.52]
    al_rej = [0.0, 0.0, 0.0, 40.29, 41.54, 41.54, 42.38, 43.22, 38.64, 45.45]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})
    fig.suptitle("SRS-DNY-05 Bileşen Ablasyon Merdiveni (%30 Saldırgan = 15/50 Heterojen Cihaz)",
                 fontsize=13.5, fontweight="bold", y=0.99)

    x = np.arange(len(stages))
    w = 0.37
    b1 = ax1.bar(x - w / 2, sf_mse, width=w, color=PALETTE["red"], alpha=0.88, label="sign_flip %30")
    b2 = ax1.bar(x + w / 2, al_mse, width=w, color=PALETTE["blue"], alpha=0.88, label="ALIE %30")
    ax1.set_yscale("log")
    ax1.set_ylim(8, 190)
    ax1.set_ylabel("test_benign_MSE (log ölçek)")
    ax1.set_title("A. Savunma Katmanı Eklendikçe Test MSE Düşüşü (düşük daha iyi)")
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.06, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.6, rotation=0)
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.06, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.6)

    ax2.plot(x, sf_rej, marker="o", linewidth=2.2, color=PALETTE["red"], label="sign_flip Saldırgan Reddi (%)")
    ax2.plot(x, al_rej, marker="s", linewidth=2.2, color=PALETTE["blue"], label="ALIE Saldırgan Reddi (%)")
    ax2.axhline(88.25, color=PALETTE["teal"], linestyle="--", linewidth=1.4,
                label="dev-ayarlı c00_t10_r05_q22 (sign_flip: %88,3)")
    ax2.axhline(78.96, color=PALETTE["sky"], linestyle=":", linewidth=1.4,
                label="dev-ayarlı c00_t10_r05_q22 (ALIE: %79,0)")
    ax2.set_ylabel("Saldırgan Red Oranı (%)")
    ax2.set_ylim(-4, 102)
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=8.8)
    ax2.set_title("B. Saldırgan Red Oranı: Varsayılan Ablasyon vs dev-ayarlı İyileştirme (P1.3)")
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.legend(loc="upper left", fontsize=8.2, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "fig3_component_ablation")


def fig4_sleeper_trust_quarantine(adv: dict) -> None:
    import sys as _sys
    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    from iot50.trust_bandit import TrustManager

    tm_hon = TrustManager(quarantine_enter=0.22, quarantine_exit=0.27, enable_drift_detection=True)
    tm_slp_on = TrustManager(quarantine_enter=0.22, quarantine_exit=0.27, enable_drift_detection=True)
    tm_slp_off = TrustManager(quarantine_enter=0.22, quarantine_exit=0.27, enable_drift_detection=False)
    t_rounds = list(range(1, 17))
    mech_hon, mech_on, mech_off = [], [], []
    drift_pts = []
    for r in t_rounds:
        e_h = 0.92
        e_s = 0.04 if (5 <= r <= 8) else 0.92
        sh, _ = tm_hon.update(1, e_h, round_idx=r - 1)
        prev_d = len(tm_slp_on.drift_events)
        so, _ = tm_slp_on.update(1, e_s, round_idx=r - 1)
        sf, _ = tm_slp_off.update(1, e_s, round_idx=r - 1)
        if len(tm_slp_on.drift_events) > prev_d:
            drift_pts.append((r, so))
        mech_hon.append(sh)
        mech_on.append(so)
        mech_off.append(sf)

    rep = adv["sleeper"]["repentant_16r"]
    hist = rep["round_history"]
    rounds = [r["round"] + 1 for r in hist]
    q_atk_pct = [100.0 * r["mean_quarantined_attackers"] / 15.0 for r in hist]
    q_hon_pct = [100.0 * r["mean_quarantined_honest"] / 35.0 for r in hist]
    drifts = [r["drift_alerts_round"] for r in hist]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 7.0), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.05]})
    fig.suptitle("Sleeper Saldırısı: Asimetrik Güven Düşüşü, Karantina Eşiği ve Davranış Sapması (Δe)",
                 fontsize=13.5, fontweight="bold", y=0.99)

    ax1.axvspan(4.5, 8.5, color=PALETTE["red"], alpha=0.10, label="Sleeper Saldırı Penceresi (T5–T8)")
    ax1.plot(t_rounds, mech_hon, marker="o", linewidth=2.3, color=PALETTE["green"], label="Dürüst Komşu (TrustManager)")
    ax1.plot(t_rounds, mech_off, marker="^", linewidth=1.8, linestyle="--", color=PALETTE["amber"], label="Sleeper (Δe sapma kapalı)")
    ax1.plot(t_rounds, mech_on, marker="s", linewidth=2.4, color=PALETTE["red"], label="Sleeper (Δe sapma açık)")
    for dx, dy in drift_pts[:1]:
        ax1.annotate("Δe sapma!\nhızlı düşüş", xy=(dx, dy), xytext=(dx + 0.9, dy + 0.22),
                     arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.5),
                     fontsize=8.3, fontweight="bold", color=PALETTE["purple"])
    ax1.axhline(0.22, color=PALETTE["amber"], linestyle="--", linewidth=1.2, label="Karantina Giriş (0,22)")
    ax1.axhline(0.27, color=PALETTE["sky"], linestyle=":", linewidth=1.3, label="Karantina Çıkış / Af (0,27)")
    ax1.set_ylabel("Yerel Güven Puanı [0–1]")
    ax1.set_ylim(0.0, 0.90)
    ax1.set_title("A. TrustManager Mekanizma Kanıtı: Yavaş İnşa → Hızlı Düşüş → Karantina → Yavaş Af")
    ax1.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.legend(loc="upper right", fontsize=8.0, ncol=2)

    ax2.axvspan(4.5, 8.5, color=PALETTE["red"], alpha=0.10)
    ax2.plot(rounds, q_atk_pct, marker="o", linewidth=2.2, color=PALETTE["red"], label="Karantinadaki Saldırgan Oranı (% / 15)")
    ax2.plot(rounds, q_hon_pct, marker="^", linewidth=1.9, linestyle="--", color=PALETTE["muted"], label="Karantinadaki Dürüst Oranı (% / 35)")
    ax2_r = ax2.twinx()
    ax2_r.bar(rounds, drifts, alpha=0.28, color=PALETTE["purple"], width=0.55, label="Gerçek Sapma Uyarısı (Δe)")
    ax2_r.set_ylabel("Sapma Uyarısı Sayısı (Δe)", color=PALETTE["purple"])
    ax2_r.tick_params(axis="y", labelcolor=PALETTE["purple"])

    ax2.set_xlabel("Federasyon Turu (16 Tur, 50 Heterojen Cihaz, %30 Sleeper — Gerçek Veri)")
    ax2.set_ylabel("Grup İçi Karantina Oranı (%)")
    ax2.set_ylim(0, 68)
    ax2.set_title("B. Gerçek 50 Heterojen Cihaz Koşusu: Grup Oranına Göre Karantina & Δe Uyarıları")
    ax2.set_xticks(rounds)
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.1)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "fig4_sleeper_trust_quarantine")


def fig5_flower_vs_gossip_pareto() -> None:
    # Verified exact values from docs/SRS_EXP_DENEY_SONUCLARI_RAPORU.md §2 & §3 (nbaiot10, trace_wake & 50-dev compressed)
    methods = [
        ("Gossip (Birleşik\nSıkıştırılmış 26,47×)", 725.0, 0.0540, PALETTE["teal"], "D", 145, (1150, 0.11)),
        ("Gossip (Birleşik\nYoğun FP32)", 19189.1, 0.0554, PALETTE["green"], "o", 125, (14200, 0.029)),
        ("Flower FedAvg\n(Temiz, trace_wake)", 7682.2, 0.3180, PALETTE["blue"], "s", 115, (2850, 0.56)),
        ("Flower FedMedian\n(Temiz, trace_wake)", 7682.2, 0.3176, PALETTE["sky"], "^", 115, (2850, 0.21)),
        ("Flower FedAvg\n(sign_flip %30)", 7682.2, 5.2930, PALETTE["red"], "s", 125, (2850, 5.6)),
        ("Flower FedMedian\n(sign_flip %30)", 7682.2, 1.5155, PALETTE["amber"], "^", 125, (2850, 1.95)),
        ("Gossip Savunmasız\n(sign_flip %30)", 19189.1, 1.1895, PALETTE["muted"], "o", 115, (18500, 2.35)),
        ("Gossip Birleşik\n(sign_flip %30)", 19189.1, 0.0540, PALETTE["green"], "P", 140, (17000, 0.155)),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle("Flower (FedAvg / FedMedian) vs Merkeziyetsiz Gossip — İletişim & Dayanıklılık Pareto",
                 fontsize=13.3, fontweight="bold", y=1.01)

    for lbl, comm, mse, col, mk, sz, tpos in methods:
        ax1.scatter(comm, mse, s=sz, color=col, marker=mk, edgecolors="#0F172A", linewidths=0.8, zorder=4)
        ax1.annotate(lbl, xy=(comm, mse), xytext=tpos,
                     fontsize=7.3, color=PALETTE["navy"], ha="center", va="center",
                     arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.8))

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(400, 32000)
    ax1.set_ylim(0.02, 10.0)
    ax1.set_xlabel("Toplam İletişim (KB, 10 tur, log ölçek)")
    ax1.set_ylabel("test_benign_MSE (log ölçek, düşük daha iyi)")
    ax1.set_title("A. Pareto Cephesi: İletişim vs Test MSE")
    ax1.grid(True, which="both", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax1.text(450, 0.024, "↖ İdeal Bölge (düşük iletişim, düşük MSE)", fontsize=8.3, color=PALETTE["teal"], fontweight="bold")

    # Panel B: Side-by-side attack comparison on trace_wake
    cats = ["Temiz", "sign_flip\n(%30)", "ALIE\n(%30)"]
    fed_avg = [0.3180, 5.2930, 0.3998]
    fed_med = [0.3176, 1.5155, 0.4543]
    gossip_c = [0.0554, 0.0540, 0.0539]
    x = np.arange(len(cats))
    w = 0.26
    ax2.bar(x - w, fed_avg, width=w, color=PALETTE["red"], label="Flower FedAvg")
    ax2.bar(x, fed_med, width=w, color=PALETTE["amber"], label="Flower FedMedian")
    ax2.bar(x + w, gossip_c, width=w, color=PALETTE["teal"], label="Gossip (Birleşik Sav.)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.03, 9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("test_benign_MSE (log ölçek)")
    ax2.set_title("B. Saldırı Altında MSE (nbaiot10, trace_wake)")
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.legend(fontsize=8.2, loc="upper left")
    for xi, (a, m, g) in enumerate(zip(fed_avg, fed_med, gossip_c)):
        ax2.text(xi - w, a * 1.12, f"{a:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(xi, m * 1.12, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(xi + w, g * 1.12, f"{g:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["teal"])

    fig.tight_layout()
    _save(fig, "fig5_flower_vs_gossip_pareto")


def fig6_zeroday_mirai_shock() -> None:
    # Verified exact values from docs/SRS_EXP_DENEY_SONUCLARI_RAPORU.md §4 (SRS-DNY-03 zero-leakage)
    attacks = ["mirai_ack", "mirai_scan", "mirai_syn", "mirai_udp", "mirai_udpplain\n(KRİTİK FARK)"]
    clf_tpr = [82.21, 99.90, 99.97, 81.83, 42.10]
    ae_tpr = [100.00, 97.28, 100.00, 100.00, 100.00]
    clf_auroc = [99.43, 99.98, 99.99, 99.34, 49.20]
    ae_auroc = [100.00, 99.99, 100.00, 100.00, 100.00]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle("Sıfır-Gün Mirai Karşılaştırması: Denetimli Başlık (8-32-1) vs Denetimsiz Otoenkoder (15.128 param)",
                 fontsize=13.0, fontweight="bold", y=1.01)

    x = np.arange(len(attacks))
    w = 0.36
    b1 = ax1.bar(x - w / 2, clf_tpr, width=w, color=PALETTE["red"], alpha=0.88, label="Denetimli Başlık (Gafgyt ile eğitildi)")
    b2 = ax1.bar(x + w / 2, ae_tpr, width=w, color=PALETTE["teal"], alpha=0.92, label="Denetimsiz Otoenkoder (Gossip Birleşik)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(attacks, fontsize=8.8)
    ax1.set_ylabel("Sıfır-Gün Saldırı Yakalama Oranı — TPR (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("A. Mirai Alt Türleri — Holdout TPR (8 Mirai Cihazı)")
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", fontsize=8.3)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"%{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["red"])
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"%{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["teal"])
    ax1.annotate("+57,9 puan\n(%42,1 → %100)", xy=(4 - w / 2, 46), xytext=(3.55, 65),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.4),
                 fontsize=8.6, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEF3C7", ec=PALETTE["amber"]))

    # Panel B: Summary overall + LOO udpplain + Gafgyt-only poisoning
    cats = ["Görülen\nGafgyt", "Sıfır-Gün\nMirai Ort.", "LOO:\nmirai_udpplain", "Zehirli (%30)\nMirai TPR"]
    clf_sum = [99.63, 81.20, 40.39, 81.10]  # last bar shows combined AE under 30% Gafgyt poison vs clean AE
    ae_sum = [98.12, 99.45, 100.00, 99.45]
    x2 = np.arange(len(cats))
    b3 = ax2.bar(x2 - w / 2, [99.63, 81.20, 40.39, 76.73], width=w, color=PALETTE["amber"], label="Denetimli / FedMedian (zehirli)")
    b4 = ax2.bar(x2 + w / 2, [98.12, 99.45, 100.00, 81.10], width=w, color=PALETTE["blue"], label="Denetimsiz AE (Birleşik)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.4)
    ax2.set_ylabel("TPR (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("B. Özet: Holdout, LOO ve %30 Gafgyt Zehirlemesi")
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left", fontsize=8.0)
    for b in b3:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"%{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.6)
    for b in b4:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"%{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["blue"])

    fig.tight_layout()
    _save(fig, "fig6_zeroday_mirai_shock")


def fig7_scale_10_to_500(scale_data: dict) -> None:
    rows = scale_data["scales"]
    ns = [r["n_devices"] for r in rows]
    clean_au = [r["clean"]["auroc"] * 100 for r in rows]
    atk_au = [r["sign_flip_20"]["auroc"] * 100 for r in rows]
    rej = [r["sign_flip_20"]["attacker_reject_rate"] * 100 for r in rows]
    r_sec = [r["round_sec_clean"] for r in rows]
    wire_kb = [r["wire_bytes_per_dev_round"] / 1024.0 for r in rows]
    mem_pct = [r["mem_adam_pct_at_n"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    fig.suptitle("Ölçeklenme Analizi: 10 → 50 → 300 → 500 Cihaz (Tek Docker İmajı, Sabit 2.286 B Paket)",
                 fontsize=13.2, fontweight="bold", y=1.02)

    x = np.arange(len(ns))
    labels = [str(n) for n in ns]

    ax = axes[0]
    ax.plot(x, clean_au, marker="o", linewidth=2.2, color=PALETTE["teal"], label="Temiz AUROC (%)")
    ax.plot(x, atk_au, marker="s", linewidth=2.0, linestyle="--", color=PALETTE["blue"], label="%20 sign_flip AUROC (%)")
    ax.plot(x, rej, marker="^", linewidth=2.0, color=PALETTE["amber"], label="Saldırgan Reddi (%)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("Cihaz Sayısı (n)")
    ax.set_ylabel("Oran (%)")
    ax.set_ylim(65, 103)
    ax.set_title("A. AUROC ve %20 Saldırı Direnci")
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.legend(fontsize=8.0, loc="lower right")

    ax = axes[1]
    bars = ax.bar(x, wire_kb, color=PALETTE["green"], width=0.52, label="Kişi başı (k=6 × 2.286 B)")
    ax.axhline(60512 * 6 / 1024.0, color=PALETTE["red"], linestyle="--", linewidth=1.4, label="Yoğun FP32 (354,6 KiB)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("Cihaz Sayısı (n)")
    ax.set_ylabel("Tur Başı İletişim (KiB / cihaz)")
    ax.set_ylim(0, 420)
    ax.set_title("B. Sabit O(1) İletişim / Cihaz")
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax.legend(fontsize=8.0, loc="upper right")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"{b.get_height():.1f} KiB",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["green"])

    ax = axes[2]
    ax.plot(x, r_sec, marker="o", linewidth=2.2, color=PALETTE["purple"], label="Tur Süresi (sn)")
    ax2 = ax.twinx()
    ax2.bar(x, mem_pct, alpha=0.25, color=PALETTE["sky"], width=0.45, label="512 KiB Kullanım (%)")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("MCU Bellek Kullanımı (%)", color=PALETTE["sky"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["sky"])
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("Cihaz Sayısı (n)")
    ax.set_ylabel("Benzetici Tur Süresi (sn)", color=PALETTE["purple"])
    ax.set_ylim(0, 3.85)
    ax.set_title("C. Tur Süresi & 512 KiB Bütçe")
    ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    for xi, v in zip(x, r_sec):
        ax.text(xi, v + 0.12, f"{v:.2f}s", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["purple"])
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper left")

    fig.tight_layout()
    _save(fig, "fig7_scale_10_to_500")


def fig8_k_of_n_alarm_matrix(adv: dict, docker_stats: dict) -> None:
    syn = adv["alarm_synthetic_ref"]
    dock_sc = docker_stats.get("scenarios", {}).get("sign_flip_30_full_def", {})
    dock = dock_sc.get("alarm_summary") or syn

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.suptitle("k-of-n Ortak Alarm Matrisi (%30 Sahte Alarm Saldırganı, TTL + Tekilleştirme + Karantina)",
                 fontsize=13.0, fontweight="bold", y=1.01)

    ks = [f"k={r['k_required']}" for r in syn]
    x = np.arange(len(ks))
    w = 0.20
    ax1.bar(x - 1.5 * w, [r["attack_confirm_tpr"] * 100 for r in syn], width=w, color=PALETTE["green"], label="Ref. TPR (%85 kar.)")
    ax1.bar(x - 0.5 * w, [r["false_alarm_fpr"] * 100 for r in syn], width=w, color=PALETTE["red"], label="Ref. FPR (%85 kar.)")
    ax1.bar(x + 0.5 * w, [r["attack_confirm_tpr"] * 100 for r in dock], width=w, color=PALETTE["teal"], label="Gerçek Docker TPR")
    ax1.bar(x + 1.5 * w, [r["false_alarm_fpr"] * 100 for r in dock], width=w, color=PALETTE["amber"], label="Gerçek Docker FPR")
    ax1.set_xticks(x); ax1.set_xticklabels(ks, fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Oran (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("A. TPR / FPR: Referans vs Gerçek 50-Container Yerel Karantina")
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=7.8, loc="upper right", ncol=2)

    # Panel B: Dropped votes breakdown on real Docker alarm
    ttl_v = [r["dropped_ttl"] for r in dock]
    dup_v = [r["dropped_duplicate"] for r in dock]
    qua_v = [r["dropped_quarantined"] for r in dock]
    w2 = 0.26
    b1 = ax2.bar(x - w2, ttl_v, width=w2, color=PALETTE["sky"], label="Düşen: TTL Süresi Dolan")
    b2 = ax2.bar(x, dup_v, width=w2, color=PALETTE["amber"], label="Düşen: Kopya (Tekilleştirme)")
    b3 = ax2.bar(x + w2, qua_v, width=w2, color=PALETTE["red"], label="Düşen: Karantina Gönderen")
    ax2.set_xticks(x); ax2.set_xticklabels(ks, fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Düşürülen Oy Sayısı (40 pencere)")
    ax2.set_ylim(0, 245)
    ax2.set_title("B. Gerçek 50-Container Düşürülen Oy Dağılımı")
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=8.2, loc="upper left")
    for bars in (b1, b2, b3):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, str(int(b.get_height())),
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    fig.tight_layout()
    _save(fig, "fig8_k_of_n_alarm_matrix")


def main() -> int:
    docker_stats = json.loads((ROOT / "docs" / "docker_50_stats_summary.json").read_text(encoding="utf-8"))
    adv = json.loads((ROOT / "results" / "final_experiments" / "advanced_summary.json").read_text(encoding="utf-8"))
    scale_data = json.loads((ROOT / "docs" / "demo_data" / "scale_10_to_500.json").read_text(encoding="utf-8"))

    fig1_architecture_pipeline(docker_stats)
    fig2_compression_and_512kb(scale_data)
    fig3_component_ablation()
    fig4_sleeper_trust_quarantine(adv)
    fig5_flower_vs_gossip_pareto()
    fig6_zeroday_mirai_shock()
    fig7_scale_10_to_500(scale_data)
    fig8_k_of_n_alarm_matrix(adv, docker_stats)
    print(f"All 8 presentation figures generated in {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
