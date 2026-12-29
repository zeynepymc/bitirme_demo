"""Attack helpers (sign_flip, ALIE, collusion_borderline, data_poison) strictly decoupled from defense."""
from __future__ import annotations

from typing import Dict, List, Set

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
) -> Dict[str, np.ndarray]:
    if attack_type in ("none", "data_poison"):
        return clone_state(w_pub)

    if attack_type == "sign_flip":
        s = np.float32(strength)
        return {k: (w_init[k] - s * (w_pub[k] - w_init[k])).astype(np.float32) for k in sorted(w_pub.keys())}

    if attack_type == "alie":
        if not honest_weights_list:
            return clone_state(w_pub)
        z = np.float32(alie_z)
        out: Dict[str, np.ndarray] = {}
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
