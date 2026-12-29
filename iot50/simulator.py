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
) -> dict:
    """Run one complete 50-device heterogeneous experiment with full telemetry."""
    t0 = time.perf_counter()
    n = len(manifest)
    dcfg = defense_cfg if defense_cfg is not None else DefenseConfig()
    dev_ids = [m["device_id"] for m in manifest]
    init_w = create_initial_weights(model_seed, input_dim=80)
    mask, mask_meta = make_shared_mask(mask_type, init_w, target_active=target_active, mask_seed=mask_seed)

    atk_ids = select_attackers(dev_ids, attacker_ratio, attack_seed) if (attack_type != "none" and attacker_ratio > 0.0) else set()
    atk_idxs = {i for i, d in enumerate(dev_ids) if d in atk_ids}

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
        ae = NumPyAutoencoder(input_dim=80, optimizer=optimizer, lr=lr)
        ae.load_state(init_w)
        ae.set_mask(mask)
        tpl = NumPyAutoencoder(input_dim=80, optimizer=optimizer, lr=lr)
        tpl.set_mask(mask)
        aes.append(ae)
        tpls.append(tpl)
        codecs.append(ErrorFeedbackCodec(mask, topk_ratio=topk_ratio, error_feedback=error_feedback, dense_fp32=dense_fp32))
        bufs.append(BoundedReassemblyBuffer(ttl_us=250_000, max_bytes=reassembly_cap_bytes))
        trusts.append(TrustManager())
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

    for t in range(rounds):
        send_us = int(t * 1_000_000)
        pre_states: List[Dict[str, np.ndarray]] = []
        post_states: List[Dict[str, np.ndarray]] = []

        for i, entry in enumerate(manifest):
            sp = bundle[entry["device_id"]]
            pre_states.append(aes[i].get_state())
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
        honest_list = [post_states[i] for i in range(n) if i not in atk_idxs]
        encoded_blobs: List[bytes] = []
        for i in range(n):
            w_pub = post_states[i]
            if i in atk_idxs and attack_type not in ("none", "data_poison"):
                w_pub = corrupt_published_weights(
                    attack_type, w_pub, init_w, honest_list,
                    strength=sign_flip_strength, alie_z=alie_z, collusion_scale=collusion_scale,
                )
            blob, cinfo = codecs[i].encode_delta(w_pub, pre_states[i])
            encoded_blobs.append(blob)
            wire_bytes_list.append(int(cinfo["wire_bytes"]))
            ratios_list.append(float(cinfo["compression_ratio"]))

        r_rec = trace_doc["round_records"][t]
        for dst in range(n):
            adj = r_rec["adj_by_dst"][str(dst)]
            cands = [int(e["src"]) for e in adj]
            chosen = set(bandits[dst].select(cands, round_idx=t))
            decoded: List[tuple[int, Dict[str, np.ndarray]]] = []
            for e in adj:
                src = int(e["src"])
                if src not in chosen:
                    continue
                chunks = fragment_payload(encoded_blobs[src], 1200)
                lost_set = {int(x) for x in e["lost_frags"]}
                delays = e["frag_delays_us"]
                msg_id = f"r{t}_s{src}_d{dst}"
                complete_blob: Optional[bytes] = None
                for fi, ch in enumerate(chunks):
                    if fi in lost_set:
                        continue
                    d_us = send_us + int(delays[fi] if fi < len(delays) else 15_000)
                    sc, bout, _ = bufs[dst].push(
                        MessageFragment(msg_id, t, t, src, dst, fi, len(chunks), send_us, d_us, ch, frag_checksum(ch))
                    )
                    if sc == "complete" and bout is not None:
                        complete_blob = bout
                if complete_blob is not None:
                    decoded.append((src, codecs[dst].decode_delta_to_state(complete_blob, pre_states[src])))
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
            if r_sum["decision"] == "accepted":
                comb_acc += 1
                trim_k_list.append(int(r_sum["trim_k"]))
            elif r_sum["decision"] == "rejected":
                comb_rej += 1

            for pr in per_peer:
                src = int(pr["src"])
                if src in atk_idxs:
                    atk_tot += 1
                    if not pr["accepted"]:
                        atk_rej += 1
                else:
                    honest_tot += 1
                    if pr["accepted"]:
                        honest_acc += 1
                trusts[dst].update(src, pr["evidence"], round_idx=t)
                bandits[dst].update_reward(src, bool(pr["accepted"]), pr["evidence"])

            w_prevs[dst] = clone_state(w_base)
            if ok_c:
                aes[dst].load_state(new_w)

    # Evaluate all 50 devices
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
        "attack_type": attack_type,
        "attacker_ratio": float(attacker_ratio),
        "n_attackers": len(atk_idxs),
        "dirty_frac": float(dirty_frac),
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
    }
