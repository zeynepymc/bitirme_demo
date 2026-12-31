"""Generate publication-quality fig9 (6-way model matrix) and fig10 (30-cell adaptive load matrix)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "docs" / "demo_data"
OUT_DIR = ROOT / "presentation_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0e161f",
        "axes.facecolor": "#121d29",
        "axes.edgecolor": "#3a4f66",
        "axes.labelcolor": "#e6edf5",
        "text.color": "#e6edf5",
        "xtick.color": "#c8d5e3",
        "ytick.color": "#c8d5e3",
        "grid.color": "#233447",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "font.size": 10,
    })


def gen_fig9_model_comparison() -> None:
    data = json.loads((DEMO_DIR / "model_comparison_6way.json").read_text(encoding="utf-8"))
    rows = data["configs"]
    labels = [r["label"].replace(" (", "\n(") for r in rows]
    aurocs = [r["clean_overall"]["auroc"] * 100.0 for r in rows]
    tprs = [r["clean_overall"]["tpr"] * 100.0 for r in rows]
    mems = [r["memory_pct_512kib"] for r in rows]
    sf_rejs = [r["sf30_attacker_reject"] * 100.0 for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=300)
    fig.suptitle("6'lı Model Karşılaştırma Matrisi — 50 Heterojen Cihaz (Gerçek Veri, 8 Tur)", fontsize=13.5, fontweight="bold", y=0.98)

    y = np.arange(len(rows))
    colors = ["#38bdf8" if r["optimizer"] == "sgd" else "#2dd4bf" for r in rows]

    # Panel 1: Clean AUROC & TPR
    ax = axes[0]
    ax.barh(y - 0.18, aurocs, height=0.34, color="#10b981", label="AUROC (%)")
    ax.barh(y + 0.18, tprs, height=0.34, color="#38bdf8", label="TPR (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Oran (%)")
    ax.set_title("Tespit Başarısı (Temiz)")
    ax.grid(axis="x")
    ax.legend(loc="lower left", fontsize=8, facecolor="#0e161f", edgecolor="#3a4f66")
    for i, (au, tp) in enumerate(zip(aurocs, tprs)):
        ax.text(au + 0.8, i - 0.18, f"{au:.1f}%", va="center", fontsize=7.5)
        ax.text(tp + 0.8, i + 0.18, f"{tp:.1f}%", va="center", fontsize=7.5)

    # Panel 2: 512 KiB RAM usage + %30 SF reject
    ax = axes[1]
    ax.barh(y - 0.18, mems, height=0.34, color=colors, label="512 KiB RAM (%)")
    ax.barh(y + 0.18, sf_rejs, height=0.34, color="#f59e0b", label="%30 SF Red (%)")
    ax.axvline(100, color="#ef4444", linestyle=":", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(rows))
    ax.set_xlim(0, 108)
    ax.set_xlabel("Yüzde (%)")
    ax.set_title("Bellek Bütçesi & Saldırı Reddi")
    ax.grid(axis="x")
    ax.legend(loc="lower left", fontsize=8, facecolor="#0e161f", edgecolor="#3a4f66")
    for i, (m, sr) in enumerate(zip(mems, sf_rejs)):
        ax.text(m + 0.8, i - 0.18, f"{m:.1f}%", va="center", fontsize=7.5)
        ax.text(sr + 0.8, i + 0.18, f"{sr:.1f}%", va="center", fontsize=7.5)

    # Panel 3: Continuous Learning dev MSE trajectories
    ax = axes[2]
    palette = ["#38bdf8", "#2dd4bf", "#a78bfa", "#f59e0b", "#10b981", "#fb7185"]
    for i, r in enumerate(rows):
        xs = np.arange(len(r["dev_mse_trajectory"]))
        ax.plot(xs, r["dev_mse_trajectory"], marker="o", linewidth=1.8, markersize=3.5, color=palette[i % len(palette)], label=r["id"].replace("_", " "))
    ax.set_xlabel("Tur")
    ax.set_ylabel("Ortalama dev MSE")
    ax.set_title("Continuous Learning Kararlılığı")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.2, facecolor="#0e161f", edgecolor="#3a4f66")

    fig.tight_layout(rect=[0, 0.0, 1, 0.93])
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"fig9_model_comparison_6way.{ext}", dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


def gen_fig10_load_matrix() -> None:
    data = json.loads((DEMO_DIR / "load_matrix_30.json").read_text(encoding="utf-8"))
    locals_l = data["local_levels"]
    nbrs_l = data["neighbor_levels"]
    cells = data["cells"]

    def _mat(mode: str, key: str) -> np.ndarray:
        m = np.zeros((len(locals_l), len(nbrs_l)), dtype=np.float64)
        for c in cells:
            if c["mode"] == mode:
                i = locals_l.index(c["local_records"])
                j = nbrs_l.index(c["neighbors"])
                m[i, j] = float(c[key])
        return m

    ram_f = _mat("fixed_k", "peak_ram_bytes") / 1024.0
    ram_a = _mat("adaptive", "peak_ram_bytes") / 1024.0
    lat_f = _mat("fixed_k", "total_lat_p95_ms")
    lat_a = _mat("adaptive", "total_lat_p95_ms")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)
    fig.suptitle("30 Hücreli Eşzamanlı Local + Gossip Yük Matrisi: Sabit-k vs Resource-Aware Adaptive", fontsize=13.5, fontweight="bold", y=0.98)

    configs = [
        (axes[0, 0], ram_f, "Sabit-k: Tepe RAM (KiB)", "magma", 250, max(600, float(ram_f.max())), "{:.0f}"),
        (axes[0, 1], ram_a, "Adaptive: Tepe RAM (KiB) — ≤ 512 KiB", "viridis", 250, 520, "{:.0f}"),
        (axes[1, 0], lat_f, "Sabit-k: Toplam Döngü P95 (ms)", "inferno", 0, max(10, float(max(lat_f.max(), lat_a.max()))), "{:.1f}"),
        (axes[1, 1], lat_a, "Adaptive: Toplam Döngü P95 (ms)", "inferno", 0, max(10, float(max(lat_f.max(), lat_a.max()))), "{:.1f}"),
    ]

    for ax, mat, title, cmap, vmin, vmax, fmt in configs:
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(nbrs_l)))
        ax.set_xticklabels([f"{x}" for x in nbrs_l])
        ax.set_yticks(np.arange(len(locals_l)))
        ax.set_yticklabels([f"{x}" for x in locals_l])
        ax.set_xlabel("Aynı Anda Gelen Komşu Sayısı")
        ax.set_ylabel("Yerel Kayıt / Aralık")
        ax.set_title(title, fontsize=11)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                flag = " !" if ("RAM" in title and val > 512.0) else ""
                ax.text(j, i, fmt.format(val) + flag, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(colors="#c8d5e3")

    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"fig10_adaptive_load_matrix.{ext}", dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    _setup_style()
    gen_fig9_model_comparison()
    gen_fig10_load_matrix()
    print("Generated fig9_model_comparison_6way.{png,svg} and fig10_adaptive_load_matrix.{png,svg}")


if __name__ == "__main__":
    main()
