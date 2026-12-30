"""Spawn 50 live isolated OS HTTP worker processes (mirroring Docker Compose 1-to-1) and run coordinator."""
from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .alarm import AlarmVote, CollaborativeAlarmAggregator
from .attacks import corrupt_published_weights, select_attackers
from .compression import ErrorFeedbackCodec, make_shared_mask
from .container_worker import _b64_to_np, _np_to_b64
from .hetero_data import build_50_device_manifest
from .memory import current_process_rss_bytes
from .net_trace import make_trace_50, make_trace_positions_50
from .numpy_ae import create_initial_weights
from .rng_streams import ALARM, rng


def _http_get(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post(url: str, payload: dict, timeout: float = 60.0) -> dict:
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _evaluate_mesh_k_of_n_alarm(
    evals: List[dict],
    quarantined_by_dev: Dict[int, Set[int]],
    atk_idxs: Set[int],
    attack_seed: int = 200,
    n_windows: int = 40,
    k_values: Tuple[int, ...] = (2, 3, 4),
) -> List[dict]:
    """Evaluate collaborative k-of-n alarm using actual container TPR/FPR and per-device local quarantine sets.

    Each receiver evaluates incoming votes ONLY against its own local quarantine set (SRS-SAV-04 / SRS-ALR-01).
    """
    n = len(evals)
    tpr_by_dev = [float(e["tpr"]) for e in evals]
    fpr_by_dev = [float(e["fpr"]) for e in evals]
    # Use device 0 as representative receiver for aggregate summary while checking mean across sampled receivers
    results: List[dict] = []
    for k_req in sorted({int(k) for k in k_values if int(k) >= 1}):
        agg = CollaborativeAlarmAggregator(k_required=k_req, ttl_us=250_000)
        tp_win = fp_win = fn_win = tn_win = 0
        # Deterministic receiver quarantine evaluation per window
        for w in range(int(n_windows)):
            g = rng(attack_seed, ALARM, n, k_req, w)
            is_attack_win = (w % 2 == 1)
            dst_idx = int(w % n)
            local_quar = quarantined_by_dev.get(dst_idx, set())
            reporters = sorted(g.choice(n, size=min(12, n), replace=False).tolist())
            for idx, src in enumerate(reporters):
                if src in atk_idxs:
                    # Attackers emit false alarms on benign windows and suppress alerts on attack windows
                    vote_alert = not is_attack_win
                else:
                    p_alert = tpr_by_dev[src] if is_attack_win else fpr_by_dev[src]
                    vote_alert = bool(g.random() < p_alert)
                delay_us = 300_000 if (idx == 0 and w % 5 == 0) else 20_000
                agg.ingest(
                    AlarmVote(f"m_{w}_{src}", w, src, dst_idx, 0, delay_us, vote_alert),
                    quarantined=local_quar,
                )
                if idx == 1:
                    agg.ingest(
                        AlarmVote(f"m_{w}_{src}_dup", w, src, dst_idx, 0, 25_000, vote_alert),
                        quarantined=local_quar,
                    )
            confirmed, _, _ = agg.evaluate_window(w)
            if is_attack_win and confirmed:
                tp_win += 1
            elif is_attack_win and not confirmed:
                fn_win += 1
            elif not is_attack_win and confirmed:
                fp_win += 1
            else:
                tn_win += 1
        results.append({
            "k_required": int(k_req),
            "attack_confirm_tpr": round(tp_win / max(tp_win + fn_win, 1), 4),
            "false_alarm_fpr": round(fp_win / max(fp_win + tn_win, 1), 4),
            "n_malicious": len(atk_idxs),
            "mean_local_quarantined": round(float(np.mean([len(quarantined_by_dev.get(i, set())) for i in range(n)])), 2),
            **agg.stats,
        })
    return results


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
    attack_type: str = "none",
    attacker_ratio: float = 0.0,
    attack_seed: int = 200,
    sign_flip_strength: float = 5.0,
    alie_z: float = 1.5,
    collusion_scale: float = 1.8,
    defense_cfg: Optional[dict] = None,
    quarantine_enter: float = 0.15,
    quarantine_exit: float = 0.22,
    run_alarm: bool = True,
    alarm_k: int = 3,
    sleeper_activate_round: int = 3,
    sleeper_deactivate_round: Optional[int] = None,
    low_slow_alpha: float = 0.65,
    sybil_rotate_ids: bool = False,
    enable_drift_detection: bool = True,
    progress_file: Optional[Path] = None,
) -> dict:
    t0 = time.perf_counter()
    n = len(urls)
    init_w = create_initial_weights(model_seed, input_dim=80)
    init_b64 = _np_to_b64(init_w)
    trace_cfg = {"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03}
    trace = make_trace_50(
        net_seed, n=n, rounds=rounds,
        cfg=trace_cfg,
        p_wake_per_device=[float(m["p_wake"]) for m in manifest],
    )
    positions_per_round = make_trace_positions_50(net_seed, n=n, rounds=rounds, cfg=trace_cfg)

    dev_ids = [m["device_id"] for m in manifest]
    atk_ids = select_attackers(dev_ids, attacker_ratio, attack_seed) if (attack_type != "none" and attacker_ratio > 0.0) else set()
    atk_idxs = {i for i, d in enumerate(dev_ids) if d in atk_ids}
    dcfg_dict = dict(defense_cfg) if defense_cfg else {}
    effective_sybil = bool(sybil_rotate_ids or attack_type == "sybil")

    # Attacker-side codec mirrors worker encoding for weight-space attacks (NEVER shared with workers; SRS-ICI-02)
    atk_codecs: Dict[int, ErrorFeedbackCodec] = {}
    if atk_idxs:
        mask_shared, _ = make_shared_mask(mask_type, init_w, target_active=10_000, mask_seed=900)
        dense_flag = (mask_type == "dense" and topk_ratio >= 1.0)
        for idx in sorted(atk_idxs):
            atk_codecs[idx] = ErrorFeedbackCodec(mask_shared, topk_ratio=topk_ratio, error_feedback=error_feedback, dense_fp32=dense_flag)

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
        "quarantine_enter": float(quarantine_enter),
        "quarantine_exit": float(quarantine_exit),
        "enable_drift_detection": bool(enable_drift_detection),
    }

    honest_acc = honest_tot = atk_rej = atk_tot = 0
    comb_acc_total = comb_rej_total = 0
    drift_alerts_total = drift_alerts_atk = drift_alerts_hon = 0
    quarantined_by_dev: Dict[int, Set[int]] = {i: set() for i in range(n)}
    v_to_real: Dict[int, int] = {}

    def _write_progress(state_str: str, r_done: int, round_stats_cur: List[dict]) -> None:
        if progress_file is None:
            return
        try:
            progress_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = progress_file.with_suffix(".tmp")
            payload = {
                "state": state_str,
                "round_done": int(r_done),
                "rounds_total": int(rounds),
                "n_devices": n,
                "attack_type": attack_type,
                "attacker_ratio": float(attacker_ratio),
                "n_attackers": len(atk_idxs),
                "attacker_indices": sorted(atk_idxs),
                "round_stats": round_stats_cur,
                "updated_at": round(time.time(), 2),
            }
            tmp_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp_p.replace(progress_file)
        except Exception:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        init_res = list(pool.map(lambda u: _http_post(f"{u}/init", init_payload), urls))

        comp_ratios: List[float] = []
        wire_bytes: List[int] = []
        round_stats: List[dict] = []
        _write_progress("running", 0, round_stats)

        for t in range(rounds):
            r_rec = trace["round_records"][t]
            tr_payload = {"round_idx": t, "train_seed": 100, "return_post_state": bool(atk_idxs)}
            pubs = list(pool.map(lambda u: _http_post(f"{u}/train_round", tr_payload), urls))
            pub_by_idx = {p["device_idx"]: p for p in pubs}
            mean_tr_loss = round(float(np.mean([float(p["train_loss"]) for p in pubs])), 5)

            if atk_idxs:
                post_states = {i: _b64_to_np(pub_by_idx[i]["post_b64"]) for i in range(n)}
                pre_states = {i: _b64_to_np(pub_by_idx[i]["base_b64"]) for i in range(n)}
                honest_list = [post_states[i] for i in range(n) if i not in atk_idxs]
                for i in sorted(atk_idxs):
                    w_corr = corrupt_published_weights(
                        attack_type,
                        post_states[i],
                        init_w,
                        honest_list,
                        strength=sign_flip_strength,
                        alie_z=alie_z,
                        collusion_scale=collusion_scale,
                        round_idx=t,
                        sleeper_activate_round=sleeper_activate_round,
                        sleeper_deactivate_round=sleeper_deactivate_round,
                        low_slow_alpha=low_slow_alpha,
                    )
                    blob_corr, cinfo_corr = atk_codecs[i].encode_delta(w_corr, pre_states[i])
                    pub_by_idx[i]["delta_b64"] = base64.b64encode(blob_corr).decode("ascii")
                    pub_by_idx[i]["codec_info"] = cinfo_corr

            for i in range(n):
                p = pub_by_idx[i]
                comp_ratios.append(float(p["codec_info"]["compression_ratio"]))
                wire_bytes.append(int(p["codec_info"]["wire_bytes"]))

            def _deliver_one(dst_idx: int) -> dict:
                adj = r_rec["adj_by_dst"][str(dst_idx)]
                packets = []
                for e in adj:
                    s_real = int(e["src"])
                    v_src = (10_000 + t * n + s_real) if (effective_sybil and s_real in atk_idxs) else s_real
                    v_to_real[v_src] = s_real
                    pub = pub_by_idx[s_real]
                    packets.append({
                        "src": s_real,
                        "v_src": v_src,
                        "delta_b64": pub["delta_b64"],
                        "base_b64": pub["base_b64"],
                        "lost_frags": e["lost_frags"],
                        "frag_delays_us": e["frag_delays_us"],
                    })
                return _http_post(
                    f"{urls[dst_idx]}/receive_round",
                    {"round_idx": t, "packets": packets, "defense_cfg": dcfg_dict},
                )

            rec_res = list(pool.map(_deliver_one, range(n)))
            r_comb_acc = int(sum(1 for r in rec_res if r["summary"]["decision"] == "accepted"))
            r_comb_rej = int(sum(1 for r in rec_res if r["summary"]["decision"] == "rejected"))
            comb_acc_total += r_comb_acc
            comb_rej_total += r_comb_rej

            r_hon_acc = r_hon_tot = r_atk_rej = r_atk_tot = 0
            r_drift_tot = r_drift_atk = r_drift_hon = 0
            hon_t_vals: List[float] = []
            atk_t_vals: List[float] = []
            q_atk_counts: List[int] = []
            q_vote_by_node: Dict[int, int] = {}
            active_edges: List[List[int]] = []

            for r in rec_res:
                dst_idx = int(r["device_idx"])
                if "quarantined_peers" in r:
                    q_list = [int(q) for q in r["quarantined_peers"]]
                    quarantined_by_dev[dst_idx] = set(q_list)
                    q_real_set = {v_to_real.get(qp, qp) for qp in q_list}
                    q_atk_counts.append(sum(1 for qp in q_real_set if qp in atk_idxs))
                    for qp in q_real_set:
                        q_vote_by_node[qp] = q_vote_by_node.get(qp, 0) + 1
                for pk, sc in (r.get("peer_trust_scores") or {}).items():
                    real_p = v_to_real.get(int(pk), int(pk))
                    if real_p in atk_idxs:
                        atk_t_vals.append(float(sc))
                    else:
                        hon_t_vals.append(float(sc))
                for de in (r.get("drift_events") or []):
                    real_p = v_to_real.get(int(de["peer"]), int(de["peer"]))
                    r_drift_tot += 1
                    drift_alerts_total += 1
                    if real_p in atk_idxs:
                        r_drift_atk += 1
                        drift_alerts_atk += 1
                    else:
                        r_drift_hon += 1
                        drift_alerts_hon += 1
                for pr in r.get("per_peer", []):
                    real_src = v_to_real.get(int(pr["src"]), int(pr["src"]))
                    if len(active_edges) < 120:
                        active_edges.append([real_src, dst_idx, 1 if pr["accepted"] else 0])
                    if real_src in atk_idxs:
                        atk_tot += 1
                        r_atk_tot += 1
                        if not pr["accepted"]:
                            atk_rej += 1
                            r_atk_rej += 1
                    else:
                        honest_tot += 1
                        r_hon_tot += 1
                        if pr["accepted"]:
                            honest_acc += 1
                            r_hon_acc += 1

            atk_active_now = False
            if atk_idxs and attack_type != "none":
                if attack_type == "sleeper":
                    atk_active_now = (t >= int(sleeper_activate_round)) and (sleeper_deactivate_round is None or t < int(sleeper_deactivate_round))
                else:
                    atk_active_now = True

            q_nodes = sorted([nid for nid, cnt in q_vote_by_node.items() if cnt >= max(2, int(round(0.20 * n)))])
            round_stats.append({
                "round": t,
                "attack_active": bool(atk_active_now),
                "mean_train_loss": mean_tr_loss,
                "mean_decoded": round(float(np.mean([r["decoded_count"] for r in rec_res])), 2),
                "combined_accepted": r_comb_acc,
                "combined_rejected": r_comb_rej,
                "honest_accept_rate": round(r_hon_acc / max(r_hon_tot, 1), 4) if r_hon_tot else None,
                "attacker_reject_rate": round(r_atk_rej / max(r_atk_tot, 1), 4) if r_atk_tot else None,
                "honest_mean_trust": round(float(np.mean(hon_t_vals)), 4) if hon_t_vals else 0.25,
                "attacker_mean_trust": round(float(np.mean(atk_t_vals)), 4) if atk_t_vals else None,
                "mean_quarantined_total": round(float(np.mean([len(s) for s in quarantined_by_dev.values()])), 2),
                "mean_quarantined_attackers": round(float(np.mean(q_atk_counts)), 2) if q_atk_counts else 0.0,
                "drift_alerts_round": int(r_drift_tot),
                "drift_alerts_on_attackers": int(r_drift_atk),
                "drift_alerts_on_honest": int(r_drift_hon),
                "quarantined_nodes": q_nodes,
                "active_edges": active_edges,
                "node_positions": positions_per_round[t],
                "max_peak_buf": int(max(r["peak_reassembly_bytes"] for r in rec_res)),
            })
            _write_progress("running", t + 1, round_stats)

        evals = list(pool.map(lambda u: _http_get(f"{u}/evaluate"), urls))
        _write_progress("completed", rounds, round_stats)

    for ev in evals:
        ev["is_attacker"] = bool(int(ev["device_idx"]) in atk_idxs)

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
    honest_rows = [e for e in evals if not e["is_attacker"]]
    alarm_summary = (
        _evaluate_mesh_k_of_n_alarm(
            evals=evals,
            quarantined_by_dev=quarantined_by_dev,
            atk_idxs=atk_idxs,
            attack_seed=attack_seed,
            k_values=tuple(sorted({2, 3, 4, int(alarm_k)})),
        )
        if run_alarm
        else []
    )

    return {
        "n_devices": n,
        "rounds": rounds,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "mask_type": mask_type,
        "mask_active_params": init_res[0]["mask_meta"]["active_params"],
        "mask_sha256": init_res[0]["mask_meta"]["mask_sha256"],
        "attack_type": attack_type,
        "attacker_ratio": float(attacker_ratio),
        "n_attackers": len(atk_idxs),
        "defense_cfg": dcfg_dict,
        "quarantine_enter": float(quarantine_enter),
        "quarantine_exit": float(quarantine_exit),
        "honest_accept_rate": round(honest_acc / max(honest_tot, 1), 4) if honest_tot else None,
        "attacker_reject_rate": round(atk_rej / max(atk_tot, 1), 4) if atk_tot else None,
        "combined_accepted": int(comb_acc_total),
        "combined_rejected": int(comb_rej_total),
        "drift_alerts_total": int(drift_alerts_total),
        "drift_alerts_on_attackers": int(drift_alerts_atk),
        "drift_alerts_on_honest": int(drift_alerts_hon),
        "mean_quarantined_per_device": round(float(np.mean([len(s) for s in quarantined_by_dev.values()])), 2),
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
        "honest_overall": {
            "test_benign_mse": round(float(np.mean([r["test_benign_mse"] for r in honest_rows])), 6),
            "fpr": round(float(np.mean([r["fpr"] for r in honest_rows])), 6),
            "tpr": round(float(np.mean([r["tpr"] for r in honest_rows])), 6),
            "auroc": round(float(np.mean([r["auroc"] for r in honest_rows])), 6),
        } if honest_rows else {},
        "by_dataset": ds_summary,
        "alarm_summary": alarm_summary,
        "round_stats": round_stats,
        "per_device": evals,
    }


def run_live_50_processes(
    rounds: int = 5,
    max_train: int = 600,
    max_eval: int = 400,
    max_eval_attacks: int = 500,
    attack_type: str = "none",
    attacker_ratio: float = 0.0,
    attack_seed: int = 200,
    sign_flip_strength: float = 5.0,
    alie_z: float = 1.5,
    collusion_scale: float = 1.8,
    defense_cfg: Optional[dict] = None,
    quarantine_enter: float = 0.15,
    quarantine_exit: float = 0.22,
    run_alarm: bool = True,
    alarm_k: int = 3,
    sleeper_activate_round: int = 3,
    sleeper_deactivate_round: Optional[int] = None,
    low_slow_alpha: float = 0.65,
    sybil_rotate_ids: bool = False,
    enable_drift_detection: bool = True,
    progress_file: Optional[Path] = None,
) -> dict:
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
        res = _run_coordinator_over_urls(
            urls,
            manifest,
            rounds=rounds,
            attack_type=attack_type,
            attacker_ratio=attacker_ratio,
            attack_seed=attack_seed,
            sign_flip_strength=sign_flip_strength,
            alie_z=alie_z,
            collusion_scale=collusion_scale,
            defense_cfg=defense_cfg,
            quarantine_enter=quarantine_enter,
            quarantine_exit=quarantine_exit,
            run_alarm=run_alarm,
            alarm_k=alarm_k,
            sleeper_activate_round=sleeper_activate_round,
            sleeper_deactivate_round=sleeper_deactivate_round,
            low_slow_alpha=low_slow_alpha,
            sybil_rotate_ids=sybil_rotate_ids,
            enable_drift_detection=enable_drift_detection,
            progress_file=progress_file,
        )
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


def run_docker_mesh_coordinator(
    manifest_path: Path,
    rounds: int = 5,
    health_timeout_sec: float = 90.0,
    attack_type: str = "none",
    attacker_ratio: float = 0.0,
    attack_seed: int = 200,
    sign_flip_strength: float = 5.0,
    alie_z: float = 1.5,
    collusion_scale: float = 1.8,
    defense_cfg: Optional[dict] = None,
    quarantine_enter: float = 0.15,
    quarantine_exit: float = 0.22,
    run_alarm: bool = True,
    alarm_k: int = 3,
    sleeper_activate_round: int = 3,
    sleeper_deactivate_round: Optional[int] = None,
    low_slow_alpha: float = 0.65,
    sybil_rotate_ids: bool = False,
    enable_drift_detection: bool = True,
    progress_file: Optional[Path] = None,
) -> dict:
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

    res = _run_coordinator_over_urls(
        urls,
        manifest,
        rounds=rounds,
        attack_type=attack_type,
        attacker_ratio=attacker_ratio,
        attack_seed=attack_seed,
        sign_flip_strength=sign_flip_strength,
        alie_z=alie_z,
        collusion_scale=collusion_scale,
        defense_cfg=defense_cfg,
        quarantine_enter=quarantine_enter,
        quarantine_exit=quarantine_exit,
        run_alarm=run_alarm,
        alarm_k=alarm_k,
        sleeper_activate_round=sleeper_activate_round,
        sleeper_deactivate_round=sleeper_deactivate_round,
        low_slow_alpha=low_slow_alpha,
        sybil_rotate_ids=sybil_rotate_ids,
        enable_drift_detection=enable_drift_detection,
        progress_file=progress_file,
    )
    res["execution_mode"] = "50_docker_containers"
    res["healthy_workers"] = len(ready)
    return res
