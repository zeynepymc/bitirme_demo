"""Aggregate real 50-container Docker outputs into docs/docker_50_stats_summary.json
and compact replay snapshots under docs/demo_data/ for the live dashboard.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _parse_mib(mem_str: str) -> float:
    raw = (mem_str or "").split("/")[0].strip()
    try:
        if raw.endswith("GiB"):
            return float(raw[:-3].strip()) * 1024.0
        if raw.endswith("MiB"):
            return float(raw[:-3].strip())
        if raw.endswith("KiB"):
            return float(raw[:-3].strip()) / 1024.0
        if raw.endswith("B"):
            return float(raw[:-1].strip()) / (1024.0 * 1024.0)
    except ValueError:
        return 0.0
    return 0.0


def _parse_cpu(cpu_str: str) -> float:
    try:
        return float((cpu_str or "0").strip().rstrip("%"))
    except ValueError:
        return 0.0


def _parse_stats_file(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    out: Dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) != 3:
            continue
        name, mem, cpu = parts[0].strip(), parts[1].strip(), parts[2].strip()
        out[name] = {
            "mem_raw": mem,
            "mem_mib": round(_parse_mib(mem), 2),
            "cpu_pct": round(_parse_cpu(cpu), 2),
        }
    return out


def _compact_nodes(manifest_map: Dict[int, dict], per_device: List[dict], stats_map: Dict[str, dict]) -> List[dict]:
    nodes: List[dict] = []
    for ev in sorted(per_device, key=lambda x: int(x["device_idx"])):
        idx = int(ev["device_idx"])
        m = manifest_map.get(idx, {})
        cname = m.get("container_name", f"iot-dev-{idx:02d}")
        st = stats_map.get(cname, {})
        nodes.append({
            "device_idx": idx,
            "container_name": cname,
            "device_id": ev.get("device_id", m.get("device_id", "")),
            "dataset": m.get("dataset", ""),
            "profile": m.get("profile", ""),
            "p_wake": m.get("p_wake", 0.65),
            "is_attacker": bool(ev.get("is_attacker", False)),
            "is_cold_start": False,
            "docker_mem_mib": st.get("mem_mib"),
            "rss_mb": round(float(ev.get("rss_bytes", 0)) / (1024 * 1024), 2),
            "test_benign_mse": round(float(ev.get("test_benign_mse", 0.0)), 4),
            "fpr": round(float(ev.get("fpr", 0.0)), 4),
            "tpr": round(float(ev.get("tpr", 0.0)), 4),
            "auroc": round(float(ev.get("auroc", 0.0)), 4),
        })
    return nodes


def main() -> int:
    final_dir = ROOT / "results" / "docker_50dev_final"
    demo_dir = ROOT / "docs" / "demo_data"
    demo_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "devices_manifest.json").read_text(encoding="utf-8"))
    manifest_map = {int(m["device_idx"]): m for m in manifest}

    mid_stats = _parse_stats_file(final_dir / "docker_stats_midrun.txt")
    post_stats = _parse_stats_file(final_dir / "docker_stats_postrun.txt")
    ref_stats = mid_stats if len([k for k in mid_stats if k.startswith("iot-dev-")]) >= 50 else post_stats
    worker_stats = {k: v for k, v in ref_stats.items() if k.startswith("iot-dev-")}
    mems = [v["mem_mib"] for v in worker_stats.values()]
    cpus = [v["cpu_pct"] for v in worker_stats.values()]
    coord_stat = ref_stats.get("iot-coord-stats") or ref_stats.get("iot-coordinator") or {}

    scenarios_order = [
        "clean",
        "sign_flip_30_no_def",
        "sign_flip_30_full_def",
        "alie_30_full_def",
        "sleeper_30_full_def",
        "collusion_30_full_def",
    ]
    loaded: Dict[str, dict] = {}
    scenarios_compact: Dict[str, dict] = {}
    for sid in scenarios_order:
        sp = final_dir / sid / "docker_mesh_summary.json"
        if not sp.exists():
            print(f"WARNING: missing {sp}", flush=True)
            continue
        doc = json.loads(sp.read_text(encoding="utf-8"))
        loaded[sid] = doc
        scenarios_compact[sid] = {
            k: doc.get(k)
            for k in (
                "execution_mode", "healthy_workers", "n_devices", "rounds", "wall_sec",
                "attack_type", "attacker_ratio", "n_attackers", "defense_cfg",
                "honest_accept_rate", "attacker_reject_rate",
                "combined_accepted", "combined_rejected",
                "drift_alerts_total", "drift_alerts_on_attackers", "drift_alerts_on_honest",
                "mean_quarantined_per_device", "compression_ratio_mean", "wire_bytes_mean",
                "max_peak_reassembly_bytes", "total_evictions",
                "rss_mb_mean", "rss_mb_max", "rss_mb_total_50",
                "overall", "honest_overall", "by_dataset", "alarm_summary",
            )
        }
        # Compact round_stats (strip heavy edge lists from summary json)
        scenarios_compact[sid]["round_stats"] = [
            {k: v for k, v in r.items() if k not in ("active_edges", "node_positions")}
            for r in doc.get("round_stats", [])
        ]

    stats_summary = {
        "cgroup_stats": {
            "source_file": "docker_stats_midrun.txt" if ref_stats is mid_stats else "docker_stats_postrun.txt",
            "n_workers_measured": len(worker_stats),
            "worker_mem_mib_min": round(float(min(mems)), 2) if mems else 0.0,
            "worker_mem_mib_mean": round(float(np.mean(mems)), 2) if mems else 0.0,
            "worker_mem_mib_median": round(float(np.median(mems)), 2) if mems else 0.0,
            "worker_mem_mib_max": round(float(max(mems)), 2) if mems else 0.0,
            "worker_mem_mib_total": round(float(sum(mems)), 2) if mems else 0.0,
            "worker_cpu_pct_mean": round(float(np.mean(cpus)), 2) if cpus else 0.0,
            "worker_cpu_pct_max": round(float(max(cpus)), 2) if cpus else 0.0,
            "worker_limit_mib": 128,
            "coordinator_stat": coord_stat,
        },
        "scenarios": scenarios_compact,
    }
    out_summary = ROOT / "docs" / "docker_50_stats_summary.json"
    out_summary.write_text(json.dumps(stats_summary, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    print(f"Wrote {out_summary}", flush=True)

    # Write compact dashboard replay JSONs with real positions, edges, and nodes
    def _write_docker_demo(demo_id: str, title: str, desc: str, src_key: str, extra: dict | None = None) -> None:
        if src_key not in loaded:
            return
        d = loaded[src_key]
        atk_idxs = sorted([int(e["device_idx"]) for e in d.get("per_device", []) if e.get("is_attacker")])
        payload = {
            "id": demo_id,
            "title": title,
            "description": desc,
            "source": f"real_50_docker_{src_key}",
            "compression_ratio_mean": d.get("compression_ratio_mean"),
            "wire_bytes_mean": d.get("wire_bytes_mean"),
            "attacker_reject_rate": d.get("attacker_reject_rate"),
            "honest_accept_rate": d.get("honest_accept_rate"),
            "combined_rejected": d.get("combined_rejected"),
            "overall": d.get("overall"),
            "honest_overall": d.get("honest_overall"),
            "alarm_summary": d.get("alarm_summary"),
            "attacker_indices": atk_idxs,
            "nodes": _compact_nodes(manifest_map, d.get("per_device", []), worker_stats),
            "round_stats": d.get("round_stats", []),
        }
        if extra:
            payload.update(extra)
        (demo_dir / f"{demo_id}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8", newline="\n")

    _write_docker_demo(
        "clean",
        "Temiz (%0 Saldırgan) — 50 Gerçek Container",
        "4 veri seti ve 3 botnet ailesi üzerinde sıkıştırılmış gossip (2.286 B, 26,47×)",
        "clean",
    )

    compare_bars = []
    if "clean" in loaded:
        compare_bars.append({"label": "Temiz", "mse": round(loaded["clean"]["overall"]["test_benign_mse"], 2), "color": "#10b981"})
    if "sign_flip_30_no_def" in loaded:
        compare_bars.append({"label": "Sav. Kapalı", "mse": round(loaded["sign_flip_30_no_def"]["overall"]["test_benign_mse"], 2), "color": "#ef4444"})
    if "sign_flip_30_full_def" in loaded:
        compare_bars.append({"label": "Tam Savunma", "mse": round(loaded["sign_flip_30_full_def"]["overall"]["test_benign_mse"], 2), "color": "#2dd4bf"})
    if "alie_30_full_def" in loaded:
        compare_bars.append({"label": "ALIE %30", "mse": round(loaded["alie_30_full_def"]["overall"]["test_benign_mse"], 2), "color": "#38bdf8"})
    if "collusion_30_full_def" in loaded:
        compare_bars.append({"label": "Collusion", "mse": round(loaded["collusion_30_full_def"]["overall"]["test_benign_mse"], 2), "color": "#f59e0b"})

    _write_docker_demo(
        "sign_flip_30",
        "%30 Sign-Flip — Savunma Kapalı vs Tam Savunma",
        "dev-ayarlı c00_t10_r05_q22 savunma hattıyla gerçek 50 Linux Docker container koşusu",
        "sign_flip_30_full_def",
        extra={"compare_bars": compare_bars},
    )
    _write_docker_demo(
        "sleeper_30",
        "%30 Sleeper — Asimetrik Güven, Sapma (Δe) & Karantina",
        "İlk 3 tur dürüst davranıp güven kazanır, 4. turda saldırıya geçer (8 tur, 50 gerçek container)",
        "sleeper_30_full_def",
    )

    # Enrich k_of_n_alarm.json with real Docker alarm output from sign_flip_30_full_def
    alarm_p = demo_dir / "k_of_n_alarm.json"
    if alarm_p.exists() and "sign_flip_30_full_def" in loaded:
        ap = json.loads(alarm_p.read_text(encoding="utf-8"))
        ap["docker_real_sign_flip_30"] = loaded["sign_flip_30_full_def"].get("alarm_summary", [])
        ap["description"] = "Sentetik %85 karantina referansı vs gerçek 50 container yerel karantina oylaması"
        alarm_p.write_text(json.dumps(ap, indent=2), encoding="utf-8", newline="\n")

    # Enrich sybil_30.json and cold_start_10.json with default_positions + nodes for topology canvas
    if "clean" in loaded and loaded["clean"].get("round_stats"):
        base_pos = loaded["clean"]["round_stats"][0].get("node_positions", [])
        base_nodes = _compact_nodes(manifest_map, loaded["clean"].get("per_device", []), worker_stats)
        for fid in ("sybil_30", "cold_start_10"):
            fp = demo_dir / f"{fid}.json"
            if fp.exists():
                doc = json.loads(fp.read_text(encoding="utf-8"))
                doc["default_positions"] = base_pos
                doc["nodes"] = [{**n, "is_attacker": False} for n in base_nodes]
                fp.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8", newline="\n")

    overview = {
        "n_containers": len(worker_stats),
        "worker_mem_mib_mean": stats_summary["cgroup_stats"]["worker_mem_mib_mean"],
        "worker_mem_mib_total": stats_summary["cgroup_stats"]["worker_mem_mib_total"],
        "compression_ratio": 26.47,
        "wire_bytes": 2286,
        "mcu_adam_pct": 73.2,
    }
    (demo_dir / "overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8", newline="\n")
    print("Dashboard demo data written under docs/demo_data/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
