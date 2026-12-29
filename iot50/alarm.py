"""Collaborative k-of-n alarm aggregator with TTL, dedup, and quarantine exclusion (SRS-ALR-01)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class AlarmVote:
    alarm_id: str
    window_id: int
    src: int
    dst: int
    send_us: int
    deliver_us: int
    is_alert: bool


class CollaborativeAlarmAggregator:
    """Confirms a collaborative alert iff >= k distinct, non-quarantined, fresh peers confirm."""

    def __init__(self, k_required: int = 3, ttl_us: int = 250_000):
        self.k_required = int(k_required)
        self.ttl_us = int(ttl_us)
        # window_id -> {src: is_alert}
        self._votes: Dict[int, Dict[int, bool]] = {}
        self.stats = {
            "total_votes": 0,
            "accepted_votes": 0,
            "dropped_ttl": 0,
            "dropped_duplicate": 0,
            "dropped_quarantined": 0,
        }

    def ingest(self, vote: AlarmVote, quarantined: Set[int] | None = None) -> Tuple[bool, str]:
        self.stats["total_votes"] += 1
        if (vote.deliver_us - vote.send_us) > self.ttl_us:
            self.stats["dropped_ttl"] += 1
            return False, "ttl_expired"
        if quarantined and vote.src in quarantined:
            self.stats["dropped_quarantined"] += 1
            return False, "quarantined_sender"
        bucket = self._votes.setdefault(int(vote.window_id), {})
        if int(vote.src) in bucket:
            self.stats["dropped_duplicate"] += 1
            return False, "duplicate_vote"
        bucket[int(vote.src)] = bool(vote.is_alert)
        self.stats["accepted_votes"] += 1
        return True, "accepted"

    def evaluate_window(self, window_id: int) -> Tuple[bool, int, int]:
        """Return `(confirmed, n_positive_votes, n_total_valid_votes)`."""
        bucket = self._votes.get(int(window_id), {})
        n_pos = sum(1 for v in bucket.values() if v)
        return (n_pos >= self.k_required), n_pos, len(bucket)


def evaluate_k_of_n_alarm_scenario(
    n_devices: int = 50,
    n_windows: int = 40,
    k_values: Tuple[int, ...] = (2, 3, 4),
    malicious_ratio: float = 0.30,
    honest_tpr: float = 0.96,
    honest_fpr: float = 0.015,
    quarantine_detection_rate: float = 0.85,
    seed: int = 700,
) -> List[dict]:
    """Evaluate k-of-n collaborative alarm confirmation & false-alarm suppression with TTL & dedup."""
    from .rng_streams import ALARM, rng

    g = rng(seed, ALARM, n_devices, n_windows, int(round(malicious_ratio * 100)))
    n_mal = int(round(n_devices * malicious_ratio))
    mal_set = set(sorted(g.choice(n_devices, size=n_mal, replace=False).tolist()))
    # Assume trust quarantine detects fraction of malicious injectors
    quar_set = {m for m in sorted(mal_set) if g.random() < quarantine_detection_rate}

    results: List[dict] = []
    for k_req in k_values:
        agg = CollaborativeAlarmAggregator(k_required=k_req, ttl_us=250_000)
        tp_win = fp_win = fn_win = tn_win = 0
        # Half attack windows, half benign windows
        for w in range(n_windows):
            is_attack_win = (w % 2 == 1)
            # Sample 12 reporting peers per window
            reporters = sorted(g.choice(n_devices, size=min(12, n_devices), replace=False).tolist())
            for idx, src in enumerate(reporters):
                if src in mal_set:
                    # Malicious peers always raise false alarms on benign, stay silent on attack
                    vote_alert = not is_attack_win
                else:
                    vote_alert = bool(g.random() < (honest_tpr if is_attack_win else honest_fpr))
                delay_us = 300_000 if (idx == 0 and w % 5 == 0) else 20_000  # periodic stale vote
                agg.ingest(
                    AlarmVote(f"a_{w}_{src}", w, src, 0, 0, delay_us, vote_alert),
                    quarantined=quar_set,
                )
                # Inject one duplicate replay per window to verify dedup
                if idx == 1:
                    agg.ingest(
                        AlarmVote(f"a_{w}_{src}_dup", w, src, 0, 0, 25_000, vote_alert),
                        quarantined=quar_set,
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
            "n_malicious": n_mal,
            "n_quarantined": len(quar_set),
            **agg.stats,
        })
    return results
