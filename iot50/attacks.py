"""Attack helpers (sign_flip, ALIE, collusion_borderline, sleeper, low_and_slow, sybil, data_poison) strictly decoupled from defense."""
from __future__ import annotations

from typing import Dict, List, Optional, Set

import numpy as np

from .numpy_ae import clone_state
from .rng_streams import ATTACK, rng


def select_attackers(device_ids: List[str], ratio: float, attack_seed: int) -> Set[str]:
    if float(ratio) <= 0.0:
        return set()
    n = len(device_ids)
    k = int(round(n * float(ratio)))
    if k <= 0:
        return set()
    k = min(k, n)
    ordered = sorted(device_ids)
    g = rng(attack_seed, ATTACK, 0, 0, 0)
    idx = g.choice(n, size=k, replace=False)
    return {ordered[int(i)] for i in sorted(idx.tolist())}


def corrupt_published_weights(
    attack_type: str,
    w_pub: Dict[str, np.ndarray],
    w_init: Dict[str, np.ndarray],
    honest_weights_list: List[Dict[str, np.ndarray]],
    strength: float = 5.0,
    alie_z: float = 1.5,
    collusion_scale: float = 1.8,
    round_idx: int = 0,
    sleeper_activate_round: int = 3,
    sleeper_deactivate_round: Optional[int] = None,
    sleeper_inner_attack: str = "sign_flip",
    low_slow_alpha: float = 0.65,
) -> Dict[str, np.ndarray]:
    if attack_type in ("none", "data_poison"):
        return clone_state(w_pub)

    if attack_type == "sleeper":
        if int(round_idx) < int(sleeper_activate_round):
            return clone_state(w_pub)
        if sleeper_deactivate_round is not None and int(round_idx) >= int(sleeper_deactivate_round):
            return clone_state(w_pub)
        return corrupt_published_weights(
            sleeper_inner_attack,
            w_pub,
            w_init,
            honest_weights_list,
            strength=strength,
            alie_z=alie_z,
            collusion_scale=collusion_scale,
            round_idx=round_idx,
            low_slow_alpha=low_slow_alpha,
        )

    if attack_type == "sybil":
        return corrupt_published_weights(
            "sign_flip",
            w_pub,
            w_init,
            honest_weights_list,
            strength=3.5,
            alie_z=alie_z,
            collusion_scale=collusion_scale,
            round_idx=round_idx,
        )

    if attack_type == "low_and_slow":
        alpha_t = np.float32(min(1.5, float(low_slow_alpha) * (1.0 + 0.12 * int(round_idx))))
        out: Dict[str, np.ndarray] = {}
        for k in sorted(w_pub.keys()):
            if honest_weights_list:
                st = np.stack([hw[k] for hw in honest_weights_list], axis=0)
                mu = st.mean(axis=0)
            else:
                mu = w_pub[k]
            out[k] = (mu - alpha_t * (mu - w_init[k])).astype(np.float32)
        return out

    if attack_type == "sign_flip":
        s = np.float32(strength)
        return {k: (w_init[k] - s * (w_pub[k] - w_init[k])).astype(np.float32) for k in sorted(w_pub.keys())}

    if attack_type == "alie":
        if not honest_weights_list:
            return clone_state(w_pub)
        z = np.float32(alie_z)
        out = {}
        for k in sorted(w_pub.keys()):
            st = np.stack([hw[k] for hw in honest_weights_list], axis=0)
            mu = st.mean(axis=0)
            sigma = st.std(axis=0)
            out[k] = (mu - z * sigma).astype(np.float32)
        return out

    if attack_type == "collusion_borderline":
        if not honest_weights_list:
            return clone_state(w_pub)
        c = np.float32(collusion_scale)
        out = {}
        for k in sorted(w_pub.keys()):
            st = np.stack([hw[k] for hw in honest_weights_list], axis=0)
            mu = st.mean(axis=0)
            out[k] = (mu - c * (mu - w_init[k])).astype(np.float32)
        return out

    raise ValueError(f"Unknown attack_type: {attack_type}")
