"""Complete configurable defense pipeline: clip, loose cosine, single val, continuous evidence,
coordinate-wise trimmed mean, trust-weighted aggregation, cap, and combined candidate validation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .numpy_ae import NumPyAutoencoder, clone_state, flatten_state, unflatten_state


@dataclass(frozen=True)
class DefenseConfig:
    use_clip: bool = True
    clip_tau: float = 2.0
    use_cosine: bool = True
    cos_min: float = -0.20
    use_single_val: bool = True
    rel_tol: float = 0.20
    use_trimmed_mean: bool = True
    trim_beta: float = 0.20
    use_trust: bool = True
    use_combined_val: bool = True
    combined_rel_tol: float = 0.20
    mix_w: float = 0.10
    total_ext_weight: float = 0.15
    use_low_trust_budget: bool = False
    low_trust_threshold: float = 0.30
    low_trust_max_share: float = 0.20
    use_soft_noniid_evidence: bool = False
    soft_rel_tol: float = 0.35
    soft_cos_hostile: float = -0.20
    mild_reject_evidence: float = 0.48


def delta_vec(w_a: Dict[str, np.ndarray], w_b: Dict[str, np.ndarray], keys: List[str]) -> np.ndarray:
    return flatten_state(w_b, keys) - flatten_state(w_a, keys)


def continuous_evidence(rel_delta: float, rel_tol: float = 0.20) -> float:
    """Map local validation `rel_delta` to continuous evidence `e in [0, 1]` (SRS-SAV-08)."""
    rd = float(rel_delta)
    tol = max(float(rel_tol), 1e-6)
    if not math.isfinite(rd):
        return 0.0
    if rd <= 0.0:
        return 1.0
    if rd <= tol:
        return float(1.0 - 0.5 * (rd / tol))
    excess = (rd - tol) / tol
    return float(0.5 * math.exp(-2.0 * excess))


def check_finite_and_shape(w_self: Dict[str, np.ndarray], w_peer: Dict[str, np.ndarray]) -> Tuple[bool, str]:
    if set(w_self.keys()) != set(w_peer.keys()):
        return False, "key_mismatch"
    for k in sorted(w_self.keys()):
        if w_peer[k].shape != w_self[k].shape:
            return False, "shape_mismatch"
        if not bool(np.isfinite(w_peer[k]).all()):
            return False, "nonfinite_value"
    return True, "ok"


def loose_cosine_check(
    w_peer: Dict[str, np.ndarray],
    w_base: Dict[str, np.ndarray],
    w_ref_prev: Optional[Dict[str, np.ndarray]],
    keys: List[str],
    cos_min: float = -0.20,
) -> Tuple[bool, Optional[float], str]:
    """Loose cosine direction test (SRS-SAV-03c). Skips and logs if either vector has zero norm."""
    if w_ref_prev is None:
        return True, None, "cosine_no_ref"
    v_peer = delta_vec(w_base, w_peer, keys)
    v_ref = delta_vec(w_ref_prev, w_base, keys)
    n_p = float(np.linalg.norm(v_peer))
    n_r = float(np.linalg.norm(v_ref))
    if n_p < 1e-12 or n_r < 1e-12:
        return True, None, "cosine_zero_norm"
    cos = float(np.dot(v_peer, v_ref) / (n_p * n_r))
    if cos < float(cos_min):
        return False, round(cos, 6), "cosine_reject"
    return True, round(cos, 6), "cosine_ok"


def coordinate_trimmed_mean(
    vecs: np.ndarray,
    weights: Optional[np.ndarray],
    trim_beta: float = 0.20,
) -> Tuple[np.ndarray, int]:
    """Coordinate-wise trimmed mean guaranteeing non-empty remaining set (SRS-SAV-03b)."""
    m = int(vecs.shape[0])
    if m == 0:
        raise ValueError("coordinate_trimmed_mean requires non-empty peer set")
    if m < 3 or float(trim_beta) <= 0.0:
        if weights is not None and float(weights.sum()) > 1e-12:
            wn = weights / float(weights.sum())
            return np.sum(vecs * wn[:, None], axis=0).astype(np.float32), 0
        return np.mean(vecs, axis=0).astype(np.float32), 0

    trim_k = min(int(math.floor(float(trim_beta) * m)), (m - 1) // 2)
    if trim_k <= 0:
        if weights is not None and float(weights.sum()) > 1e-12:
            wn = weights / float(weights.sum())
            return np.sum(vecs * wn[:, None], axis=0).astype(np.float32), 0
        return np.mean(vecs, axis=0).astype(np.float32), 0

    order = np.argsort(vecs, axis=0)
    sorted_vals = np.take_along_axis(vecs, order, axis=0)
    kept = sorted_vals[trim_k : m - trim_k, :]
    if weights is not None and float(weights.sum()) > 1e-12:
        w_sorted = weights[order][trim_k : m - trim_k, :]
        denom = np.maximum(np.sum(w_sorted, axis=0), 1e-12)
        agg = np.sum(kept * w_sorted, axis=0) / denom
        return agg.astype(np.float32), int(trim_k)
    return np.mean(kept, axis=0).astype(np.float32), int(trim_k)


def aggregate_and_validate_round(
    w_base: Dict[str, np.ndarray],
    w_prev_round: Optional[Dict[str, np.ndarray]],
    incoming_peers: List[Tuple[int, Dict[str, np.ndarray]]],
    model_tpl: NumPyAutoencoder,
    accept_val_x: np.ndarray,
    cfg: DefenseConfig,
    trust_scores: Optional[Dict[int, float]] = None,
    quarantined: Optional[Set[int]] = None,
) -> Tuple[bool, Dict[str, np.ndarray], List[dict], dict]:
    """Run full configurable defense pipeline for one device's received round messages.

    Returns `(combined_accepted, new_weights, per_peer_decisions, round_summary)`.
    """
    keys = sorted(w_base.keys())
    quar = quarantined or set()
    t_map = trust_scores or {}

    saved_state = model_tpl.get_state()
    model_tpl.load_state(w_base)
    l_base = model_tpl.mse_loss(accept_val_x)

    seen_src: Set[int] = set()
    accepted_vecs: List[np.ndarray] = []
    accepted_weights: List[float] = []
    accepted_srcs: List[int] = []
    per_peer: List[dict] = []
    zero_norm_events = 0

    for src_idx, w_peer in incoming_peers:
        s = int(src_idx)
        if s in seen_src:
            per_peer.append({"src": s, "accepted": False, "reason": "duplicate_sender", "evidence": 0.0, "cos": None, "rel_delta": None})
            continue
        seen_src.add(s)

        if cfg.use_trust and s in quar:
            # Quarantine gate: probe only via single validation if needed for forgiveness, NEVER aggregate
            ok, _ = check_finite_and_shape(w_base, w_peer)
            if not ok:
                per_peer.append({"src": s, "accepted": False, "reason": "quarantined_nonfinite", "evidence": 0.0, "cos": None, "rel_delta": None})
                continue
            d_probe = delta_vec(w_base, w_peer, keys)
            if cfg.use_clip and cfg.clip_tau > 0.0:
                nrm = float(np.linalg.norm(d_probe))
                if nrm > cfg.clip_tau:
                    d_probe = d_probe * (cfg.clip_tau / max(nrm, 1e-12))
            w_cand_q = unflatten_state(flatten_state(w_base, keys) + cfg.mix_w * d_probe, w_base, keys)
            model_tpl.load_state(w_cand_q)
            l_q = model_tpl.mse_loss(accept_val_x)
            rd_q = (l_q - l_base) / max(l_base, 1e-8)
            ev_q = continuous_evidence(rd_q, cfg.rel_tol)
            per_peer.append({"src": s, "accepted": False, "reason": "quarantined_probe", "evidence": round(ev_q, 6), "cos": None, "rel_delta": round(rd_q, 6), "quarantined": True})
            continue

        ok, s_reason = check_finite_and_shape(w_base, w_peer)
        if not ok:
            per_peer.append({"src": s, "accepted": False, "reason": s_reason, "evidence": 0.0, "cos": None, "rel_delta": None})
            continue

        # 1. Loose cosine check
        cos_val: Optional[float] = None
        if cfg.use_cosine:
            c_ok, cos_val, c_reason = loose_cosine_check(w_peer, w_base, w_prev_round, keys, cos_min=cfg.cos_min)
            if c_reason == "cosine_zero_norm":
                zero_norm_events += 1
            if not c_ok:
                if cfg.use_soft_noniid_evidence:
                    is_mild = cos_val is not None and float(cos_val) >= float(cfg.soft_cos_hostile)
                    ev_c = float(cfg.mild_reject_evidence) if is_mild else 0.05
                    reason_c = "cosine_mild_noniid" if is_mild else "cosine_hostile_reject"
                else:
                    ev_c = 0.15
                    reason_c = c_reason
                per_peer.append({"src": s, "accepted": False, "reason": reason_c, "evidence": round(ev_c, 6), "cos": cos_val, "rel_delta": None})
                continue

        # 2. Norm clip update delta
        d_vec = delta_vec(w_base, w_peer, keys)
        raw_norm = float(np.linalg.norm(d_vec))
        was_clipped = False
        if cfg.use_clip and cfg.clip_tau > 0.0 and raw_norm > cfg.clip_tau:
            d_vec = d_vec * (float(cfg.clip_tau) / max(raw_norm, 1e-12))
            was_clipped = True
        w_eff = unflatten_state(flatten_state(w_base, keys) + d_vec, w_base, keys)

        # 3. Single local validation + continuous evidence e in [0, 1]
        rel_delta: Optional[float] = None
        if cfg.use_single_val:
            w_blend = {k: ((1.0 - cfg.mix_w) * w_base[k] + cfg.mix_w * w_eff[k]).astype(np.float32) for k in keys}
            model_tpl.load_state(w_blend)
            l_cand = model_tpl.mse_loss(accept_val_x)
            rel_delta = (l_cand - l_base) / max(l_base, 1e-8)
            ev = continuous_evidence(rel_delta, cfg.rel_tol)
            if not (math.isfinite(l_cand) and rel_delta <= cfg.rel_tol):
                if cfg.use_soft_noniid_evidence and math.isfinite(l_cand) and rel_delta <= float(cfg.soft_rel_tol):
                    ev_out = float(cfg.mild_reject_evidence)
                    reason_out = "mild_noniid_rel_tol"
                else:
                    ev_out = ev
                    reason_out = "exceeds_rel_tol"
                per_peer.append({
                    "src": s, "accepted": False, "reason": reason_out,
                    "evidence": round(ev_out, 6), "cos": cos_val, "rel_delta": round(rel_delta, 6),
                    "was_clipped": was_clipped, "raw_norm": round(raw_norm, 5),
                })
                continue
        else:
            ev = 1.0

        tw = float(t_map.get(s, 0.25)) if cfg.use_trust else 1.0
        accepted_vecs.append(flatten_state(w_eff, keys))
        accepted_weights.append(max(tw, 1e-4))
        accepted_srcs.append(s)
        per_peer.append({
            "src": s, "accepted": True, "reason": "accepted",
            "evidence": round(ev, 6), "cos": cos_val,
            "rel_delta": round(rel_delta, 6) if rel_delta is not None else None,
            "was_clipped": was_clipped, "raw_norm": round(raw_norm, 5), "trust_w": round(tw, 4),
        })

    if not accepted_vecs:
        model_tpl.load_state(saved_state)
        return False, clone_state(w_base), per_peer, {
            "decision": "skipped", "reason": "no_accepted_peers",
            "m_accepted": 0, "trim_k": 0, "ext_weight": 0.0,
            "zero_norm_events": zero_norm_events, "rel_delta_combined": 0.0,
        }

    # 4. Aggregate accepted peer vectors (low-trust budget + coordinate-wise trimmed mean + trust weighting)
    mat = np.stack(accepted_vecs, axis=0)
    m = len(accepted_vecs)
    ext_w = min(float(cfg.total_ext_weight), float(m) * float(cfg.mix_w))
    low_trust_count = 0
    low_trust_budget_applied = False
    low_trust_share_after = 0.0

    w_arr = np.asarray(accepted_weights, dtype=np.float64) if cfg.use_trust else None
    if cfg.use_trust and cfg.use_low_trust_budget and w_arr is not None:
        low_idx = [j for j, tw in enumerate(accepted_weights) if tw < cfg.low_trust_threshold]
        high_idx = [j for j, tw in enumerate(accepted_weights) if tw >= cfg.low_trust_threshold]
        low_trust_count = len(low_idx)
        if low_idx and high_idx:
            low_sum = float(w_arr[low_idx].sum())
            tot_sum = float(w_arr.sum())
            s_low = low_sum / max(tot_sum, 1e-12)
            if s_low > cfg.low_trust_max_share:
                w_arr[low_idx] *= (float(cfg.low_trust_max_share) / max(s_low, 1e-12))
                w_arr[high_idx] *= ((1.0 - float(cfg.low_trust_max_share)) / max(1.0 - s_low, 1e-12))
                low_trust_budget_applied = True
            low_trust_share_after = float(w_arr[low_idx].sum() / max(float(w_arr.sum()), 1e-12))
        elif low_idx and not high_idx:
            ext_w = min(ext_w, float(cfg.total_ext_weight) * float(cfg.low_trust_max_share))
            low_trust_budget_applied = True
            low_trust_share_after = float(cfg.low_trust_max_share)

    if cfg.use_trimmed_mean:
        agg_vec, trim_k = coordinate_trimmed_mean(mat, w_arr, trim_beta=cfg.trim_beta)
    else:
        if w_arr is not None and float(w_arr.sum()) > 1e-12:
            agg_vec = np.sum(mat * (w_arr / float(w_arr.sum()))[:, None], axis=0).astype(np.float32)
        else:
            agg_vec = np.mean(mat, axis=0).astype(np.float32)
        trim_k = 0

    w_agg = unflatten_state(agg_vec, w_base, keys)
    w_combined = {k: ((1.0 - ext_w) * w_base[k] + ext_w * w_agg[k]).astype(np.float32) for k in keys}

    # 5. Combined candidate validation (+1 forward pass, V09/V10)
    if cfg.use_combined_val:
        model_tpl.load_state(w_combined)
        l_comb = model_tpl.mse_loss(accept_val_x)
        rd_comb = (l_comb - l_base) / max(l_base, 1e-8)
        comb_ok = bool(math.isfinite(l_comb) and rd_comb <= cfg.combined_rel_tol)
    else:
        rd_comb = 0.0
        comb_ok = True

    model_tpl.load_state(saved_state)
    summary = {
        "decision": "accepted" if comb_ok else "rejected",
        "reason": "combined_ok" if comb_ok else "combined_exceeds_rel_tol",
        "m_accepted": m,
        "accepted_srcs": accepted_srcs,
        "trim_k": int(trim_k),
        "ext_weight": round(ext_w, 6),
        "zero_norm_events": int(zero_norm_events),
        "rel_delta_combined": round(float(rd_comb), 6),
        "low_trust_count": int(low_trust_count),
        "low_trust_budget_applied": bool(low_trust_budget_applied),
        "low_trust_share_after": round(float(low_trust_share_after), 6),
    }
    return comb_ok, (w_combined if comb_ok else clone_state(w_base)), per_peer, summary
