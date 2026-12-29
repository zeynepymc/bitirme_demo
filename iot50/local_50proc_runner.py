"""Spawn 50 live isolated OS HTTP worker processes (mirroring Docker Compose 1-to-1) and run coordinator."""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np

from .container_worker import _np_to_b64
from .hetero_data import build_50_device_manifest
from .memory import current_process_rss_bytes
from .net_trace import make_trace_50
from .numpy_ae import create_initial_weights


def _http_get(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post(url: str, payload: dict, timeout: float = 60.0) -> dict:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _run_coordinator_over_urls(
    urls: List[str],
    manifest: List[dict],
    rounds: int = 5,
    net_seed: int = 777,
    model_seed: int = 42,
    mask_type: str = "erk_like",
    topk_ratio: float = 0.10,
    error_feedback: bool = True,
    k_select: int = 6,
    bandit_mode: str = "thompson",
) -> dict:
    t0 = time.perf_counter()
    n = len(urls)
    init_w = create_initial_weights(model_seed, input_dim=80)
    init_b64 = _np_to_b64(init_w)
    trace = make_trace_50(
        net_seed, n=n, rounds=rounds,
        cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03},
        p_wake_per_device=[float(m["p_wake"]) for m in manifest],
    )

    init_payload = {
        "init_weights": init_b64,
        "mask_type": mask_type,
        "target_active": 10_000,
        "mask_seed": 900,
        "topk_ratio": topk_ratio,
        "error_feedback": error_feedback,
        "optimizer": "adam",
        "lr": 1e-3,
        "reassembly_cap_bytes": 92_160,
        "bandit_mode": bandit_mode,
        "k_select": k_select,
    }

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        init_res = list(pool.map(lambda u: _http_post(f"{u}/init", init_payload), urls))

        comp_ratios: List[float] = []
        wire_bytes: List[int] = []
        round_stats: List[dict] = []

        for t in range(rounds):
            r_rec = trace["round_records"][t]
            tr_payload = {"round_idx": t, "train_seed": 100}
            pubs = list(pool.map(lambda u: _http_post(f"{u}/train_round", tr_payload), urls))
            pub_by_idx = {p["device_idx"]: p for p in pubs}
            for p in pubs:
                comp_ratios.append(float(p["codec_info"]["compression_ratio"]))
                wire_bytes.append(int(p["codec_info"]["wire_bytes"]))

            def _deliver_one(dst_idx: int) -> dict:
                adj = r_rec["adj_by_dst"][str(dst_idx)]
                packets = []
                for e in adj:
                    pub = pub_by_idx[int(e["src"])]
                    packets.append({
                        "src": int(e["src"]),
                        "delta_b64": pub["delta_b64"],
                        "base_b64": pub["base_b64"],
                        "lost_frags": e["lost_frags"],
                        "frag_delays_us": e["frag_delays_us"],
                    })
                return _http_post(
                    f"{urls[dst_idx]}/receive_round",
                    {"round_idx": t, "packets": packets, "defense_cfg": {}},
                )

            rec_res = list(pool.map(_deliver_one, range(n)))
            round_stats.append({
                "round": t,
                "mean_decoded": round(float(np.mean([r["decoded_count"] for r in rec_res])), 2),
                "combined_accepted": int(sum(1 for r in rec_res if r["summary"]["decision"] == "accepted")),
                "combined_rejected": int(sum(1 for r in rec_res if r["summary"]["decision"] == "rejected")),
                "max_peak_buf": int(max(r["peak_reassembly_bytes"] for r in rec_res)),
            })

        evals = list(pool.map(lambda u: _http_get(f"{u}/evaluate"), urls))

    rss_list = [int(e["rss_bytes"]) for e in evals]
    # Group metrics by dataset source
    by_ds: Dict[str, dict] = {}
    for entry, ev in zip(manifest, evals):
        by_ds.setdefault(entry["dataset"], []).append(ev)
    ds_summary = {
        ds: {
            "count": len(rows),
            "test_benign_mse": round(float(np.mean([r["test_benign_mse"] for r in rows])), 6),
            "fpr": round(float(np.mean([r["fpr"] for r in rows])), 6),
            "tpr": round(float(np.mean([r["tpr"] for r in rows])), 6),
            "auroc": round(float(np.mean([r["auroc"] for r in rows])), 6),
        }
        for ds, rows in sorted(by_ds.items())
    }

    return {
        "n_devices": n,
        "rounds": rounds,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "mask_type": mask_type,
        "mask_active_params": init_res[0]["mask_meta"]["active_params"],
        "mask_sha256": init_res[0]["mask_meta"]["mask_sha256"],
        "compression_ratio_mean": round(float(np.mean(comp_ratios)), 3),
        "wire_bytes_mean": round(float(np.mean(wire_bytes)), 1),
        "max_peak_reassembly_bytes": int(max(e["peak_reassembly_bytes"] for e in evals)),
        "total_evictions": int(sum(e["evict_count"] for e in evals)),
        "rss_mb_mean": round(float(np.mean(rss_list)) / (1024 * 1024), 2),
        "rss_mb_max": round(float(np.max(rss_list)) / (1024 * 1024), 2),
        "rss_mb_total_50": round(float(np.sum(rss_list)) / (1024 * 1024), 2),
        "overall": {
            "train_mse": round(float(np.mean([e["train_mse"] for e in evals])), 6),
            "dev_mse": round(float(np.mean([e["dev_mse"] for e in evals])), 6),
            "test_benign_mse": round(float(np.mean([e["test_benign_mse"] for e in evals])), 6),
            "fpr": round(float(np.mean([e["fpr"] for e in evals])), 6),
            "tpr": round(float(np.mean([e["tpr"] for e in evals])), 6),
            "auroc": round(float(np.mean([e["auroc"] for e in evals])), 6),
        },
        "by_dataset": ds_summary,
        "round_stats": round_stats,
        "per_device": evals,
    }


def run_live_50_processes(rounds: int = 5, max_train: int = 600, max_eval: int = 400, max_eval_attacks: int = 500) -> dict:
    """Spawn 50 isolated OS Python worker processes running HTTP microservices, coordinate, and reap cleanly."""
    manifest = build_50_device_manifest()
    procs: List[subprocess.Popen] = []
    urls: List[str] = []
    root_dir = Path(__file__).resolve().parent.parent

    try:
        for entry in manifest:
            port = int(entry["local_port"])
            env = os.environ.copy()
            env.update({
                "DEVICE_IDX": str(entry["device_idx"]),
                "DEVICE_ID": str(entry["device_id"]),
                "DATA_FILE": str(entry["npz_path"]),
                "HOST": "127.0.0.1",
                "PORT": str(port),
                "PROFILE_JSON": json.dumps({
                    "profile": entry["profile"],
                    "p_wake": entry["p_wake"],
                    "local_epochs": entry["local_epochs"],
                    "batch_size": entry["batch_size"],
                }),
                "MAX_TRAIN": str(max_train),
                "MAX_EVAL": str(max_eval),
                "MAX_EVAL_ATTACKS": str(max_eval_attacks),
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            })
            p = subprocess.Popen(
                [sys.executable, "-m", "iot50.container_worker"],
                cwd=str(root_dir),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            procs.append(p)
            urls.append(f"http://127.0.0.1:{port}")

        # Wait until all 50 HTTP workers pass /health (max 60s)
        deadline = time.time() + 60.0
        ready = set()
        while len(ready) < len(urls) and time.time() < deadline:
            for i, u in enumerate(urls):
                if i in ready:
                    continue
                try:
                    h = _http_get(f"{u}/health", timeout=1.5)
                    if h.get("status") == "ok":
                        ready.add(i)
                except Exception:
                    pass
            if len(ready) < len(urls):
                time.sleep(0.15)
        if len(ready) != len(urls):
            raise RuntimeError(f"Only {len(ready)}/{len(urls)} live HTTP workers became healthy")

        live_rss_before = [current_process_rss_bytes(p.pid) for p in procs]
        res = _run_coordinator_over_urls(urls, manifest, rounds=rounds)
        res["execution_mode"] = "50_live_isolated_http_processes"
        res["healthy_workers"] = len(ready)
        res["rss_before_mb_mean"] = round(float(np.mean(live_rss_before)) / (1024 * 1024), 2)
        return res
    finally:
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        for p in procs:
            try:
                p.wait(timeout=5.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass


def run_docker_mesh_coordinator(manifest_path: Path, rounds: int = 5, health_timeout_sec: float = 90.0) -> dict:
    """Same coordinator targeting Docker Compose hostnames http://iot-dev-XX:8000."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    urls = [f"http://{m['container_name']}:{m['container_port']}" for m in manifest]

    # Wait until all 50 Docker containers report healthy before starting rounds
    deadline = time.time() + float(health_timeout_sec)
    ready: set[int] = set()
    last_reported = -1
    while len(ready) < len(urls) and time.time() < deadline:
        for i, u in enumerate(urls):
            if i in ready:
                continue
            try:
                h = _http_get(f"{u}/health", timeout=2.0)
                if h.get("status") == "ok":
                    ready.add(i)
            except Exception:
                pass
        if len(ready) != last_reported:
            print(f"[coordinator] healthy containers: {len(ready)}/{len(urls)}", flush=True)
            last_reported = len(ready)
        if len(ready) < len(urls):
            time.sleep(0.5)

    if len(ready) != len(urls):
        missing = [manifest[i]["container_name"] for i in range(len(urls)) if i not in ready]
        raise RuntimeError(f"Only {len(ready)}/{len(urls)} Docker containers became healthy; missing: {missing[:10]}")

    res = _run_coordinator_over_urls(urls, manifest, rounds=rounds)
    res["execution_mode"] = "50_docker_containers"
    res["healthy_workers"] = len(ready)
    return res
