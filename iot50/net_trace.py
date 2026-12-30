"""Immutable 50-device network trace generator (keyed 5-int SeedSequence, SHA-256 verified)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Union

import numpy as np

from .rng_streams import NET_LINK_DELAY, NET_LINK_LOSS, NET_POS, NET_WAKE, rng

TRACE_SCHEMA_VERSION = "iot50-trace-v1"


def make_trace_50(net_seed: int, n: int, rounds: int, cfg: dict, p_wake_per_device: List[float] | None = None) -> dict:
    area = float(cfg.get("area", 100.0))
    comm_range = float(cfg.get("range", 58.0))
    step_std = float(cfg.get("step", 4.0))
    default_pw = float(cfg.get("p_wake", 0.65))
    frags = int(cfg.get("frags", 2))
    p_loss = float(cfg.get("p_loss", 0.005))
    mean_delay = float(cfg.get("mean_delay", 0.03))
    round_period_us = int(cfg.get("round_period_us", 1_000_000))

    pw_arr = (
        np.asarray(p_wake_per_device, dtype=np.float64)
        if p_wake_per_device is not None and len(p_wake_per_device) == n
        else np.full(n, default_pw, dtype=np.float64)
    )

    pos = rng(net_seed, NET_POS).uniform(0.0, area, (n, 2))
    round_records: List[dict] = []
    for t in range(rounds):
        step = rng(net_seed, NET_POS, t + 1).normal(0.0, step_std, (n, 2))
        pos = np.clip(pos + step, 0.0, area)
        awake = (rng(net_seed, NET_WAKE, t).random(n) < pw_arr).tolist()
        send_us = int(t * round_period_us)

        # Compact adjacency list per receiver: reachable awake senders + link loss/delay
        adj_by_dst: Dict[str, List[dict]] = {}
        for r in range(n):
            reachable: List[dict] = []
            for s in range(n):
                if s == r or not awake[s]:
                    continue
                dist = float(np.linalg.norm(pos[s] - pos[r]))
                if dist > comm_range:
                    continue
                g_loss = rng(net_seed, NET_LINK_LOSS, t, s, r)
                g_delay = rng(net_seed, NET_LINK_DELAY, t, s, r)
                lost = g_loss.random(frags) < p_loss
                delays = g_delay.exponential(mean_delay, frags)
                delays_us = [int(round(float(d) * 1_000_000.0)) for d in delays]
                lost_list = [int(i) for i in np.flatnonzero(lost).tolist()]
                reachable.append({
                    "src": s,
                    "lost_frags": lost_list,
                    "frag_delays_us": delays_us,
                })
            adj_by_dst[str(r)] = reachable

        round_records.append({
            "round": t,
            "send_us": send_us,
            "awake": [bool(x) for x in awake],
            "adj_by_dst": adj_by_dst,
        })

    blob = json.dumps(round_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()
    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "net_seed": int(net_seed),
        "n": int(n),
        "rounds": int(rounds),
        "frags": int(frags),
        "trace_sha256": digest,
        "round_records": round_records,
    }


def save_trace_50(path: Union[str, Path], doc: dict) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return doc["trace_sha256"]


def make_trace_positions_50(net_seed: int, n: int, rounds: int, cfg: dict) -> List[List[List[float]]]:
    """Reproduce exact per-round node (x, y) coordinates matching `make_trace_50` without altering its SHA-256."""
    area = float(cfg.get("area", 100.0))
    step_std = float(cfg.get("step", 4.0))
    pos = rng(net_seed, NET_POS).uniform(0.0, area, (n, 2))
    out: List[List[List[float]]] = []
    for t in range(rounds):
        step = rng(net_seed, NET_POS, t + 1).normal(0.0, step_std, (n, 2))
        pos = np.clip(pos + step, 0.0, area)
        out.append([[round(float(x), 2), round(float(y), 2)] for x, y in pos])
    return out


def make_trace_scaled(
    net_seed: int,
    n: int,
    rounds: int,
    cfg: dict,
    p_wake_per_device: List[float] | None = None,
    include_positions: bool = False,
) -> dict:
    """Vectorized scalable trace generator for 10/50/300/500 devices.

    When `scale_area=True` and `n > 50`, scales the square side length by `sqrt(n / 50)` so radio
    neighborhood degree stays physically realistic instead of growing quadratically.
    """
    import math

    base_area = float(cfg.get("area", 100.0))
    scale_area = bool(cfg.get("scale_area", True))
    area = base_area * math.sqrt(float(n) / 50.0) if (scale_area and n > 50) else base_area
    comm_range = float(cfg.get("range", 58.0))
    step_std = float(cfg.get("step", 4.0))
    default_pw = float(cfg.get("p_wake", 0.65))
    frags = int(cfg.get("frags", 2))
    p_loss = float(cfg.get("p_loss", 0.005))
    mean_delay = float(cfg.get("mean_delay", 0.03))
    round_period_us = int(cfg.get("round_period_us", 1_000_000))

    pw_arr = (
        np.asarray(p_wake_per_device, dtype=np.float64)
        if p_wake_per_device is not None and len(p_wake_per_device) == n
        else np.full(n, default_pw, dtype=np.float64)
    )

    pos = rng(net_seed, NET_POS).uniform(0.0, area, (n, 2))
    round_records: List[dict] = []
    for t in range(rounds):
        step = rng(net_seed, NET_POS, t + 1).normal(0.0, step_std, (n, 2))
        pos = np.clip(pos + step, 0.0, area)
        awake = rng(net_seed, NET_WAKE, t).random(n) < pw_arr
        send_us = int(t * round_period_us)

        diff = pos[:, None, :] - pos[None, :, :]
        dist_sq = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        range_sq = comm_range ** 2
        in_range = (dist_sq <= range_sq)
        np.fill_diagonal(in_range, False)

        # Row r = receiver, col s = sender (must be awake)
        valid_mask = in_range & awake[None, :]
        adj_by_dst: Dict[str, List[dict]] = {}
        for r in range(n):
            srcs = np.flatnonzero(valid_mask[r])
            reachable: List[dict] = []
            for s_np in srcs:
                s = int(s_np)
                g_loss = rng(net_seed, NET_LINK_LOSS, t, s, r)
                g_delay = rng(net_seed, NET_LINK_DELAY, t, s, r)
                lost = g_loss.random(frags) < p_loss
                delays = g_delay.exponential(mean_delay, frags)
                delays_us = [int(round(float(d) * 1_000_000.0)) for d in delays]
                lost_list = [int(i) for i in np.flatnonzero(lost).tolist()]
                reachable.append({
                    "src": s,
                    "lost_frags": lost_list,
                    "frag_delays_us": delays_us,
                })
            adj_by_dst[str(r)] = reachable

        rec: dict = {
            "round": t,
            "send_us": send_us,
            "awake": [bool(x) for x in awake.tolist()],
            "adj_by_dst": adj_by_dst,
        }
        if include_positions:
            rec["positions"] = [[round(float(x), 2), round(float(y), 2)] for x, y in pos]
        round_records.append(rec)

    return {
        "schema_version": f"{TRACE_SCHEMA_VERSION}-scaled",
        "net_seed": int(net_seed),
        "n": int(n),
        "area": round(area, 3),
        "rounds": int(rounds),
        "frags": int(frags),
        "round_records": round_records,
    }
