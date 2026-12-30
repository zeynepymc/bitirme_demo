"""Local-only asymmetric trust with quarantine/forgiveness (SRS-SAV-04/05) & UCB/Thompson Bandit selector."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from .rng_streams import SELECT, rng


class TrustManager:
    """Device-local asymmetric trust manager (scores are NEVER shared with peers)."""

    def __init__(
        self,
        t_min: float = 0.05,
        t_max: float = 0.95,
        t_init: float = 0.25,
        eta_up: float = 0.10,
        eta_down: float = 0.45,
        quarantine_enter: float = 0.15,
        quarantine_exit: float = 0.22,
        enable_drift_detection: bool = True,
        drift_window: int = 3,
        drift_delta_thresh: float = 0.25,
        drift_high_trust_min: float = 0.35,
        drift_penalty_mult: float = 1.65,
    ):
        assert 0.0 <= t_min < t_init < t_max < 1.0, "SRS-SAV-04a requires t_min < t_init < t_max < 1"
        assert eta_down > eta_up > 0.0, "SRS-SAV-04b requires asymmetric drop > rise"
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.t_init = float(t_init)
        self.eta_up = float(eta_up)
        self.eta_down = float(eta_down)
        self.quarantine_enter = float(quarantine_enter)
        self.quarantine_exit = float(quarantine_exit)
        self.enable_drift_detection = bool(enable_drift_detection)
        self.drift_window = int(drift_window)
        self.drift_delta_thresh = float(drift_delta_thresh)
        self.drift_high_trust_min = float(drift_high_trust_min)
        self.drift_penalty_mult = float(drift_penalty_mult)
        self._scores: Dict[int, float] = {}
        self._quarantined: Set[int] = set()
        self._ev_history: Dict[int, List[float]] = {}
        self.events: List[dict] = []
        self.drift_events: List[dict] = []

    def score(self, peer_idx: int) -> float:
        return self._scores.get(int(peer_idx), self.t_init)

    def scores_snapshot(self) -> Dict[int, float]:
        return {int(k): round(float(v), 4) for k, v in self._scores.items()}

    def is_quarantined(self, peer_idx: int) -> bool:
        return int(peer_idx) in self._quarantined

    def quarantined_peers(self) -> Set[int]:
        return set(self._quarantined)

    def update(self, peer_idx: int, evidence: float, round_idx: int = -1) -> Tuple[float, bool]:
        """Update trust from continuous local evidence `e in [0, 1]`.

        - High evidence (`e >= 0.5`): slow asymmetric rise proportional to `(e - 0.5) * 2`.
        - Low evidence (`e < 0.5`): fast asymmetric drop proportional to `(0.5 - e) * 2`.
        - Behavior shift (`delta_e`): if a high-trust peer's recent evidence drops sharply below
          its prior `drift_window` average, apply `drift_penalty_mult` and record a drift event.
        - Connection drops never call `update()` so they never lower trust (SRS-SAV-05b).
        """
        p = int(peer_idx)
        e = float(np.clip(evidence, 0.0, 1.0))
        prev = self.score(p)
        hist = self._ev_history.setdefault(p, [])
        hist.append(e)

        eff_eta_down = self.eta_down
        drift_rec: dict | None = None
        if self.enable_drift_detection and len(hist) >= 3 and prev >= self.drift_high_trust_min and e < 0.5:
            prior = hist[max(0, len(hist) - 1 - self.drift_window) : -1]
            recent = hist[-min(2, len(hist) - 1) :]
            baseline_e = float(np.mean(prior))
            recent_e = float(np.mean(recent))
            delta_e = baseline_e - recent_e
            if delta_e >= self.drift_delta_thresh:
                eff_eta_down = min(0.95, self.eta_down * self.drift_penalty_mult)
                drift_rec = {
                    "round": int(round_idx),
                    "peer": p,
                    "event": "behavior_shift",
                    "baseline_e": round(baseline_e, 4),
                    "recent_e": round(recent_e, 4),
                    "delta_e": round(delta_e, 4),
                    "prev_trust": round(prev, 4),
                }

        if e >= 0.5:
            strength = (e - 0.5) * 2.0  # in [0, 1]
            new_s = prev + self.eta_up * strength * (self.t_max - prev)
        else:
            strength = (0.5 - e) * 2.0  # in (0, 1]
            new_s = prev - eff_eta_down * strength * (prev - self.t_min)
        new_s = float(np.clip(new_s, self.t_min, self.t_max))
        self._scores[p] = new_s

        if drift_rec is not None:
            drift_rec["new_trust"] = round(new_s, 4)
            self.drift_events.append(drift_rec)
            self.events.append(drift_rec)

        was_q = p in self._quarantined
        if not was_q and new_s < self.quarantine_enter:
            self._quarantined.add(p)
            self.events.append({"round": int(round_idx), "peer": p, "event": "quarantine_enter", "prev": round(prev, 4), "new": round(new_s, 4), "e": round(e, 4)})
        elif was_q and e >= 0.5 and new_s >= self.quarantine_exit:
            self._quarantined.discard(p)
            self.events.append({"round": int(round_idx), "peer": p, "event": "quarantine_exit", "prev": round(prev, 4), "new": round(new_s, 4), "e": round(e, 4)})
        return new_s, (p in self._quarantined)


class BanditSelector:
    """Neighbor selector with candidate pool (10-15), 1-2 exploration slots, and UCB / Thompson rewards.

    Reward updates ONLY from accepted updates (never from raw network deliveries).
    """

    def __init__(
        self,
        device_idx: int,
        mode: str = "thompson",
        pool_size: int = 15,
        k_select: int = 6,
        n_explore: int = 2,
        select_seed: int = 400,
    ):
        if mode not in ("random", "ucb", "thompson"):
            raise ValueError(f"Unsupported bandit mode: {mode}")
        self.device_idx = int(device_idx)
        self.mode = mode
        self.pool_size = int(pool_size)
        self.k_select = int(k_select)
        self.n_explore = int(n_explore)
        self.select_seed = int(select_seed)
        # Beta(alpha, beta) posteriors + pull/reward counts
        self._pulls: Dict[int, int] = {}
        self._reward_sum: Dict[int, float] = {}
        self._alpha: Dict[int, float] = {}
        self._beta: Dict[int, float] = {}
        self._total_pulls: int = 0

    def update_reward(self, peer_idx: int, accepted: bool, evidence: float) -> None:
        """Record reward ONLY from accepted updates (failed/rejected gives 0 reward)."""
        p = int(peer_idx)
        r = float(np.clip(evidence, 0.0, 1.0)) if accepted else 0.0
        self._pulls[p] = self._pulls.get(p, 0) + 1
        self._reward_sum[p] = self._reward_sum.get(p, 0.0) + r
        self._alpha[p] = self._alpha.get(p, 1.0) + r
        self._beta[p] = self._beta.get(p, 1.0) + (1.0 - r)
        self._total_pulls += 1

    def select(self, candidates: Sequence[int], round_idx: int) -> List[int]:
        """Select up to `k_select` peers from reachable candidate pool (size capped at `pool_size`)."""
        cands = sorted({int(c) for c in candidates if int(c) != self.device_idx})
        if not cands:
            return []
        g = rng(self.select_seed, SELECT, self.device_idx, int(round_idx), 0)

        # Restrict to pool_size (10-15) deterministically
        if len(cands) > self.pool_size:
            p_idx = g.choice(len(cands), size=self.pool_size, replace=False)
            pool = sorted([cands[int(i)] for i in p_idx])
        else:
            pool = cands

        k = min(self.k_select, len(pool))
        if self.mode == "random":
            chosen = g.choice(pool, size=k, replace=False)
            return sorted([int(x) for x in chosen.tolist()])

        n_exp = min(self.n_explore, k)
        n_exploit = k - n_exp

        # Score pool arms
        t_tot = max(self._total_pulls, 1)
        scored: List[Tuple[float, int]] = []
        for p in pool:
            if self.mode == "ucb":
                cnt = self._pulls.get(p, 0)
                if cnt == 0:
                    sc = float(10.0 + g.uniform(0.0, 1e-3))
                else:
                    mean_r = self._reward_sum.get(p, 0.0) / float(cnt)
                    sc = mean_r + math.sqrt(2.0 * math.log(t_tot + 1.0) / float(cnt))
            else:  # thompson
                a = self._alpha.get(p, 1.0)
                b = self._beta.get(p, 1.0)
                sc = float(g.beta(a, b))
            scored.append((sc, p))

        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen_list = [p for _, p in scored[:n_exploit]]
        remaining = [p for p in pool if p not in set(chosen_list)]
        if n_exp > 0 and remaining:
            exp_idx = g.choice(len(remaining), size=min(n_exp, len(remaining)), replace=False)
            for i in exp_idx.tolist():
                chosen_list.append(remaining[int(i)])
        return sorted(chosen_list)
