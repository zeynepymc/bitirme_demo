"""Fast in-process 50-device heterogeneous simulator executing the EXACT same protocol modules."""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from .attacks import corrupt_published_weights, select_attackers
from .compression import ErrorFeedbackCodec, make_shared_mask
from .defense import DefenseConfig, aggregate_and_validate_round
from .hetero_data import inject_dirty_training_rows
from .numpy_ae import NumPyAutoencoder, clone_state, create_initial_weights
from .rng_streams import DATA, rng
from .transport import BoundedReassemblyBuffer, DEFAULT_REASSEMBLY_CAP_BYTES, MessageFragment, frag_checksum, fragment_payload
from .trust_bandit import BanditSelector, TrustManager


def _auroc_numpy(tb: np.ndarray, ta: np.ndarray) -> float:
    if len(tb) == 0 or len(ta) == 0:
        return 0.0
    y = np.concatenate([np.zeros(len(tb), dtype=np.int8), np.ones(len(ta), dtype=np.int8)])
    s = np.concatenate([tb, ta])
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    tpr_c = tp / max(float(y.sum()), 1.0)
    fpr_c = fp / max(float((1 - y).sum()), 1.0)
    return float(np.trapezoid(tpr_c, fpr_c)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_c, fpr_c))


def run_50dev_experiment(
    manifest: List[dict],
    bundle: Dict[str, dict],
    trace_doc: dict,
    rounds: int = 8,
    model_seed: int = 42,
    train_seed: int = 100,
    attack_seed: int = 200,
    select_seed: int = 400,
    mask_type: str = "erk_like",
    target_active: int = 10_000,
    mask_seed: int = 900,
    topk_ratio: float = 0.10,
    dense_fp32: bool = False,
    error_feedback: bool = True,
    optimizer: str = "adam",
    lr: float = 1e-3,
    activation: str = "relu",
    init_mode: str = "kaiming_uniform",
    reassembly_cap_bytes: int = DEFAULT_REASSEMBLY_CAP_BYTES,
    defense_cfg: Optional[DefenseConfig] = None,
    bandit_mode: str = "thompson",
    k_select: int = 6,
    pool_size: int = 15,
    n_explore: int = 2,
    attack_type: str = "none",
    attacker_ratio: float = 0.0,
    sign_flip_strength: float = 5.0,
    alie_z: float = 1.5,
    collusion_scale: float = 1.8,
    dirty_frac: float = 0.0,
    noisy_train_std: float = 0.0,
    loss_clip_c: float = 0.0,
    use_anchor: bool = False,
    local_only: bool = False,
    fpr_target: float = 0.01,
    quarantine_enter: float = 0.15,
    quarantine_exit: float = 0.22,
    sleeper_activate_round: int = 3,
    sleeper_deactivate_round: Optional[int] = None,
    sleeper_inner_attack: str = "sign_flip",
    low_slow_alpha: float = 0.65,
    sybil_rotate_ids: bool = False,
    cold_start_ratio: float = 0.0,
    cold_start_join_round: int = 4,
    enable_drift_detection: bool = True,
    drift_window: int = 3,
    drift_delta_thresh: float = 0.25,
    drift_high_trust_min: float = 0.35,
    drift_penalty_mult: float = 1.65,
    record_round_history: bool = False,
) -> dict:
    """Run one complete N-device heterogeneous experiment with full telemetry."""
    t0 = time.perf_counter()
    n = len(manifest)
    dcfg = defense_cfg if defense_cfg is not None else DefenseConfig()
    dev_ids = [m["device_id"] for m in manifest]
    init_w = create_initial_weights(model_seed, input_dim=80, init_mode=init_mode)
    mask, mask_meta = make_shared_mask(mask_type, init_w, target_active=target_active, mask_seed=mask_seed)

    atk_ids = select_attackers(dev_ids, attacker_ratio, attack_seed) if (attack_type != "none" and attacker_ratio > 0.0) else set()
    atk_idxs = {i for i, d in enumerate(dev_ids) if d in atk_ids}

    cold_start_idxs: set[int] = set()
    if float(cold_start_ratio) > 0.0:
        honest_pool = [i for i in range(n) if i not in atk_idxs]
        n_cold = min(len(honest_pool), max(1, int(round(n * float(cold_start_ratio)))))
        if n_cold > 0:
            gc = rng(select_seed, DATA, n, int(round(float(cold_start_ratio) * 100)), 99)
            picked = gc.choice(len(honest_pool), size=n_cold, replace=False)
            cold_start_idxs = {honest_pool[int(x)] for x in sorted(picked.tolist())}

    aes: List[NumPyAutoencoder] = []
    tpls: List[NumPyAutoencoder] = []
    codecs: List[ErrorFeedbackCodec] = []
    bufs: List[BoundedReassemblyBuffer] = []
    trusts: List[TrustManager] = []
    bandits: List[BanditSelector] = []
    w_prevs: List[Optional[Dict[str, np.ndarray]]] = [None] * n
    train_data: List[np.ndarray] = []

    for i, entry in enumerate(manifest):
        sp = bundle[entry["device_id"]]
        ae = NumPyAutoencoder(input_dim=80, optimizer=optimizer, lr=lr, activation=activation)
        ae.load_state(init_w)
        ae.set_mask(mask)
        tpl = NumPyAutoencoder(input_dim=80, optimizer=optimizer, lr=lr, activation=activation)
        tpl.set_mask(mask)
        aes.append(ae)
        tpls.append(tpl)
        codecs.append(ErrorFeedbackCodec(mask, topk_ratio=topk_ratio, error_feedback=error_feedback, dense_fp32=dense_fp32))
        bufs.append(BoundedReassemblyBuffer(ttl_us=250_000, max_bytes=reassembly_cap_bytes))
        trusts.append(TrustManager(
            quarantine_enter=quarantine_enter,
            quarantine_exit=quarantine_exit,
            enable_drift_detection=enable_drift_detection,
            drift_window=drift_window,
            drift_delta_thresh=drift_delta_thresh,
            drift_high_trust_min=drift_high_trust_min,
            drift_penalty_mult=drift_penalty_mult,
        ))
        bandits.append(BanditSelector(i, mode=bandit_mode, pool_size=pool_size, k_select=k_select, n_explore=n_explore, select_seed=select_seed))
        if dirty_frac > 0.0:
            tr = inject_dirty_training_rows(sp["train"], sp["poison_pool"], dirty_frac, attack_seed, i)
        else:
            tr = sp["train"]
        train_data.append(tr)

    wire_bytes_list: List[int] = []
    ratios_list: List[float] = []
    zero_norm_total = 0
    trim_k_list: List[int] = []
    honest_acc = honest_tot = atk_rej = atk_tot = 0
    comb_acc = comb_rej = 0
    drift_alerts_total = drift_alerts_atk = drift_alerts_hon = 0
    low_trust_budget_hits_total = 0
    round_history: List[dict] = []
    effective_sybil = bool(sybil_rotate_ids or attack_type == "sybil")

    for t in range(rounds):
        send_us = int(t * 1_000_000)
        pre_states: List[Dict[str, np.ndarray]] = []
        post_states: List[Dict[str, np.ndarray]] = []
        active_set = {i for i in range(n) if (i not in cold_start_idxs or t >= int(cold_start_join_round))}

        for i, entry in enumerate(manifest):
            sp = bundle[entry["device_id"]]
            pre_states.append(aes[i].get_state())
            if i in active_set:
                aes[i].train_round(
                    train_data[i],
                    round_idx=t,
                    train_seed=train_seed,
                    device_idx=i,
                    local_epochs=int(entry["local_epochs"]),
                    batch_size=int(entry["batch_size"]),
                    noisy_train_std=noisy_train_std,
                    loss_clip_c=loss_clip_c,
                    anchor_x=sp.get("anchor") if use_anchor else None,
                )
            post_states.append(aes[i].get_state())

        if local_only:
            continue

        # Build honest snapshots for weight-space attacks
        honest_list = [post_states[i] for i in active_set if i not in atk_idxs]
        encoded_blobs: List[bytes] = [b""] * n
        for i in sorted(active_set):
            w_pub = post_states[i]
            if i in atk_idxs and attack_type not in ("none", "data_poison"):
                w_pub = corrupt_published_weights(
                    attack_type, w_pub, init_w, honest_list,
                    strength=sign_flip_strength, alie_z=alie_z, collusion_scale=collusion_scale,
                    round_idx=t,
                    sleeper_activate_round=sleeper_activate_round,
                    sleeper_deactivate_round=sleeper_deactivate_round,
                    sleeper_inner_attack=sleeper_inner_attack,
                    low_slow_alpha=low_slow_alpha,
                )
            blob, cinfo = codecs[i].encode_delta(w_pub, pre_states[i])
            encoded_blobs[i] = blob
            wire_bytes_list.append(int(cinfo["wire_bytes"]))
            ratios_list.append(float(cinfo["compression_ratio"]))

        r_hon_acc = r_hon_tot = r_atk_rej = r_atk_tot = 0
        r_comb_acc = r_comb_rej = r_lt_hits = 0
        r_drift_tot = r_drift_atk = r_drift_hon = 0
        v_to_real: Dict[int, int] = {}

        r_rec = trace_doc["round_records"][t]
        for dst in sorted(active_set):
            adj = r_rec["adj_by_dst"][str(dst)]
            active_adj = [e for e in adj if int(e["src"]) in active_set]
            cands = [int(e["src"]) for e in active_adj]
            chosen = set(bandits[dst].select(cands, round_idx=t))
            decoded: List[tuple[int, Dict[str, np.ndarray]]] = []
            for e in active_adj:
                src = int(e["src"])
                if src not in chosen:
                    continue
                v_src = (10_000 + t * n + src) if (effective_sybil and src in atk_idxs) else src
                v_to_real[v_src] = src
                chunks = fragment_payload(encoded_blobs[src], 1200)
                lost_set = {int(x) for x in e["lost_frags"]}
                delays = e["frag_delays_us"]
                msg_id = f"r{t}_s{v_src}_d{dst}"
                complete_blob: Optional[bytes] = None
                for fi, ch in enumerate(chunks):
                    if fi in lost_set:
                        continue
                    d_us = send_us + int(delays[fi] if fi < len(delays) else 15_000)
                    sc, bout, _ = bufs[dst].push(
                        MessageFragment(msg_id, t, t, v_src, dst, fi, len(chunks), send_us, d_us, ch, frag_checksum(ch))
                    )
                    if sc == "complete" and bout is not None:
                        complete_blob = bout
                if complete_blob is not None:
                    decoded.append((v_src, codecs[dst].decode_delta_to_state(complete_blob, pre_states[src])))
            bufs[dst].flush_expired(send_us + 1_000_000)

            sp_dst = bundle[manifest[dst]["device_id"]]
            w_base = post_states[dst]
            t_map = {s: trusts[dst].score(s) for s, _ in decoded}
            ok_c, new_w, per_peer, r_sum = aggregate_and_validate_round(
                w_base=w_base,
                w_prev_round=w_prevs[dst],
                incoming_peers=decoded,
                model_tpl=tpls[dst],
                accept_val_x=sp_dst["accept_val"],
                cfg=dcfg,
                trust_scores=t_map,
                quarantined=trusts[dst].quarantined_peers(),
            )
            zero_norm_total += int(r_sum["zero_norm_events"])
            if r_sum.get("low_trust_budget_applied"):
                low_trust_budget_hits_total += 1
                r_lt_hits += 1
            if r_sum["decision"] == "accepted":
                comb_acc += 1
                r_comb_acc += 1
                trim_k_list.append(int(r_sum["trim_k"]))
            elif r_sum["decision"] == "rejected":
                comb_rej += 1
                r_comb_rej += 1

            prev_drift_len = len(trusts[dst].drift_events)
            for pr in per_peer:
                v_src = int(pr["src"])
                real_src = v_to_real.get(v_src, v_src)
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
                trusts[dst].update(v_src, pr["evidence"], round_idx=t)
                bandits[dst].update_reward(real_src, bool(pr["accepted"]), pr["evidence"])

            new_drifts = trusts[dst].drift_events[prev_drift_len:]
            for de in new_drifts:
                real_p = v_to_real.get(int(de["peer"]), int(de["peer"]))
                drift_alerts_total += 1
                r_drift_tot += 1
                if real_p in atk_idxs:
                    drift_alerts_atk += 1
                    r_drift_atk += 1
                else:
                    drift_alerts_hon += 1
                    r_drift_hon += 1

            w_prevs[dst] = clone_state(w_base)
            if ok_c:
                aes[dst].load_state(new_w)

        if record_round_history:
            hon_t_vals: List[float] = []
            atk_t_vals: List[float] = []
            cs_t_vals: List[float] = []
            q_tot_list: List[int] = []
            q_atk_list: List[int] = []
            q_hon_list: List[int] = []
            for dst in sorted(active_set):
                qset = trusts[dst].quarantined_peers()
                q_tot_list.append(len(qset))
                if effective_sybil:
                    q_atk_list.append(sum(1 for qp in qset if (qp in atk_idxs or qp >= 10_000)))
                    q_hon_list.append(sum(1 for qp in qset if (qp not in atk_idxs and qp < 10_000)))
                else:
                    q_atk_list.append(sum(1 for qp in qset if qp in atk_idxs))
                    q_hon_list.append(sum(1 for qp in qset if qp not in atk_idxs))
                for p, sc in trusts[dst]._scores.items():
                    if effective_sybil and p >= 10_000:
                        atk_t_vals.append(float(sc))
                    elif p in atk_idxs:
                        atk_t_vals.append(float(sc))
                    else:
                        hon_t_vals.append(float(sc))
                        if p in cold_start_idxs:
                            cs_t_vals.append(float(sc))

            dv_mses: List[float] = []
            cs_dv_mses: List[float] = []
            vet_dv_mses: List[float] = []
            auroc_all: List[float] = []
            auroc_hon: List[float] = []
            cs_aurocs: List[float] = []
            for i in range(n):
                sp = bundle[manifest[i]["device_id"]]
                dm = float(aes[i].mse_loss(sp["dev"]))
                dv_mses.append(dm)
                if i in cold_start_idxs:
                    cs_dv_mses.append(dm)
                else:
                    vet_dv_mses.append(dm)
                tb_sc = aes[i].mse_per_sample(sp["test_benign"])
                ta_sc = aes[i].mse_per_sample(sp["test_attack"])
                au = _auroc_numpy(tb_sc, ta_sc)
                auroc_all.append(au)
                if i not in atk_idxs:
                    auroc_hon.append(au)
                if i in cold_start_idxs:
                    cs_aurocs.append(au)

            atk_active_now = False
            if atk_idxs and attack_type not in ("none",):
                if attack_type == "sleeper":
                    atk_active_now = (t >= int(sleeper_activate_round)) and (sleeper_deactivate_round is None or t < int(sleeper_deactivate_round))
                else:
                    atk_active_now = True

            round_history.append({
                "round": int(t),
                "attack_active": bool(atk_active_now),
                "active_devices": len(active_set),
                "honest_mean_trust": round(float(np.mean(hon_t_vals)), 4) if hon_t_vals else 0.25,
                "attacker_mean_trust": round(float(np.mean(atk_t_vals)), 4) if atk_t_vals else None,
                "mean_quarantined_total": round(float(np.mean(q_tot_list)), 3) if q_tot_list else 0.0,
                "mean_quarantined_attackers": round(float(np.mean(q_atk_list)), 3) if q_atk_list else 0.0,
                "mean_quarantined_honest": round(float(np.mean(q_hon_list)), 3) if q_hon_list else 0.0,
                "drift_alerts_round": int(r_drift_tot),
                "drift_alerts_on_attackers": int(r_drift_atk),
                "drift_alerts_on_honest": int(r_drift_hon),
                "combined_accepted": int(r_comb_acc),
                "combined_rejected": int(r_comb_rej),
                "low_trust_budget_hits": int(r_lt_hits),
                "honest_accept_rate": round(r_hon_acc / max(r_hon_tot, 1), 4) if r_hon_tot else None,
                "attacker_reject_rate": round(r_atk_rej / max(r_atk_tot, 1), 4) if r_atk_tot else None,
                "overall_dev_mse": round(float(np.mean(dv_mses)), 4),
                "overall_auroc": round(float(np.mean(auroc_all)), 4),
                "honest_auroc": round(float(np.mean(auroc_hon)), 4) if auroc_hon else 0.0,
                "cold_start_dev_mse": round(float(np.mean(cs_dv_mses)), 4) if cs_dv_mses else None,
                "cold_start_auroc": round(float(np.mean(cs_aurocs)), 4) if cs_aurocs else None,
                "cold_start_mean_trust_received": round(float(np.mean(cs_t_vals)), 4) if cs_t_vals else None,
                "veteran_dev_mse": round(float(np.mean(vet_dv_mses)), 4) if vet_dv_mses else None,
            })

    # Evaluate all N devices
    per_dev: List[dict] = []
    by_ds: Dict[str, List[dict]] = {}
    for i, entry in enumerate(manifest):
        sp = bundle[entry["device_id"]]
        tr_sc = aes[i].mse_per_sample(sp["train"])
        dv_sc = aes[i].mse_per_sample(sp["dev"])
        cal_sc = aes[i].mse_per_sample(sp["cal"])
        tb_sc = aes[i].mse_per_sample(sp["test_benign"])
        ta_sc = aes[i].mse_per_sample(sp["test_attack"])
        thr = float(np.percentile(cal_sc, 100.0 * (1.0 - float(fpr_target)))) if len(cal_sc) else float("inf")
        row = {
            "device_idx": i,
            "device_id": entry["device_id"],
            "dataset": entry["dataset"],
            "train_mse": round(float(tr_sc.mean()), 6),
            "dev_mse": round(float(dv_sc.mean()), 6),
            "test_benign_mse": round(float(tb_sc.mean()), 6),
            "fpr": round(float((tb_sc > thr).mean()), 6) if len(tb_sc) else 0.0,
            "tpr": round(float((ta_sc > thr).mean()), 6) if len(ta_sc) else 0.0,
            "auroc": round(_auroc_numpy(tb_sc, ta_sc), 6),
            "peak_reassembly_bytes": int(bufs[i].peak_bytes),
            "evict_count": int(bufs[i].evict_count),
            "is_attacker": bool(i in atk_idxs),
            "is_cold_start": bool(i in cold_start_idxs),
        }
        per_dev.append(row)
        by_ds.setdefault(entry["dataset"], []).append(row)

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
    honest_rows = [r for r in per_dev if not r["is_attacker"]]

    return {
        "n_devices": n,
        "rounds": rounds,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "mask_type": mask_type,
        "mask_active_params": mask_meta["active_params"],
        "mask_sha256": mask_meta["mask_sha256"],
        "error_feedback": bool(error_feedback),
        "dense_fp32": bool(dense_fp32),
        "wire_bytes_mean": round(float(np.mean(wire_bytes_list)), 1) if wire_bytes_list else 0.0,
        "compression_ratio_mean": round(float(np.mean(ratios_list)), 3) if ratios_list else 1.0,
        "max_peak_reassembly_bytes": int(max(b.peak_bytes for b in bufs)),
        "total_evictions": int(sum(b.evict_count for b in bufs)),
        "zero_norm_events": int(zero_norm_total),
        "mean_trim_k": round(float(np.mean(trim_k_list)), 2) if trim_k_list else 0.0,
        "honest_accept_rate": round(honest_acc / max(honest_tot, 1), 4) if honest_tot else None,
        "attacker_reject_rate": round(atk_rej / max(atk_tot, 1), 4) if atk_tot else None,
        "combined_accepted": comb_acc,
        "combined_rejected": comb_rej,
        "drift_alerts_total": int(drift_alerts_total),
        "drift_alerts_on_attackers": int(drift_alerts_atk),
        "drift_alerts_on_honest": int(drift_alerts_hon),
        "low_trust_budget_hits_total": int(low_trust_budget_hits_total),
        "cold_start_count": len(cold_start_idxs),
        "attack_type": attack_type,
        "attacker_ratio": float(attacker_ratio),
        "n_attackers": len(atk_idxs),
        "dirty_frac": float(dirty_frac),
        "quarantine_enter": float(quarantine_enter),
        "quarantine_exit": float(quarantine_exit),
        "overall": {
            "train_mse": round(float(np.mean([r["train_mse"] for r in per_dev])), 6),
            "dev_mse": round(float(np.mean([r["dev_mse"] for r in per_dev])), 6),
            "test_benign_mse": round(float(np.mean([r["test_benign_mse"] for r in per_dev])), 6),
            "fpr": round(float(np.mean([r["fpr"] for r in per_dev])), 6),
            "tpr": round(float(np.mean([r["tpr"] for r in per_dev])), 6),
            "auroc": round(float(np.mean([r["auroc"] for r in per_dev])), 6),
        },
        "honest_overall": {
            "test_benign_mse": round(float(np.mean([r["test_benign_mse"] for r in honest_rows])), 6),
            "fpr": round(float(np.mean([r["fpr"] for r in honest_rows])), 6),
            "tpr": round(float(np.mean([r["tpr"] for r in honest_rows])), 6),
            "auroc": round(float(np.mean([r["auroc"] for r in honest_rows])), 6),
        } if honest_rows else {},
        "by_dataset": ds_summary,
        "round_history": round_history,
    }
