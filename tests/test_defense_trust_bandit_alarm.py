"""Tests for loose cosine, trimmed mean, continuous evidence, asymmetric trust/quarantine, bandit, and k-of-n alarm."""
from __future__ import annotations

import numpy as np

from iot50.alarm import AlarmVote, CollaborativeAlarmAggregator
from iot50.defense import continuous_evidence, coordinate_trimmed_mean, loose_cosine_check
from iot50.numpy_ae import create_initial_weights
from iot50.trust_bandit import BanditSelector, TrustManager


def test_loose_cosine_rejects_opposite_and_handles_zero_norm() -> None:
    w0 = create_initial_weights(1, input_dim=80)
    keys = sorted(w0.keys())
    w_base = {k: (v + 0.1).astype(np.float32) for k, v in w0.items()}
    w_opp = {k: (v - 0.1).astype(np.float32) for k, v in w0.items()}

    ok_opp, cos_opp, reason_opp = loose_cosine_check(w_opp, w_base, w0, keys, cos_min=-0.20)
    assert ok_opp is False and reason_opp == "cosine_reject" and cos_opp is not None and cos_opp < -0.9

    ok_zero, cos_zero, reason_zero = loose_cosine_check(w_base, w_base, w0, keys, cos_min=-0.20)
    assert ok_zero is True and cos_zero is None and reason_zero == "cosine_zero_norm"


def test_trimmed_mean_removes_outliers_and_never_empty() -> None:
    vecs = np.array([
        [1.0, 1.0],
        [1.1, 0.9],
        [0.9, 1.1],
        [1.0, 1.0],
        [100.0, -100.0],  # outlier
    ], dtype=np.float32)
    agg, trim_k = coordinate_trimmed_mean(vecs, weights=None, trim_beta=0.20)
    assert trim_k == 1
    assert abs(float(agg[0]) - 1.0333) < 0.05
    assert abs(float(agg[1]) - 1.0) < 0.05


def test_continuous_evidence_and_asymmetric_trust_quarantine_forgiveness() -> None:
    assert continuous_evidence(-0.05, 0.20) == 1.0
    assert abs(continuous_evidence(0.20, 0.20) - 0.5) < 1e-6
    assert 0.0 < continuous_evidence(0.60, 0.20) < 0.2

    tm = TrustManager(t_min=0.05, t_max=0.95, t_init=0.25, eta_up=0.10, eta_down=0.45, quarantine_enter=0.15, quarantine_exit=0.22)
    # Single bad update drops trust faster than one good update raises it
    t_up, _ = tm.update(1, evidence=1.0, round_idx=0)
    t_dn, q_dn = tm.update(2, evidence=0.0, round_idx=0)
    assert (0.25 - t_dn) > (t_up - 0.25)
    # Repeated bad updates trigger quarantine
    for r in range(1, 4):
        _, q_dn = tm.update(2, evidence=0.0, round_idx=r)
    assert q_dn is True
    # Sustained good probes allow gradual forgiveness out of quarantine
    for r in range(4, 14):
        _, q_dn = tm.update(2, evidence=1.0, round_idx=r)
    assert q_dn is False
    assert tm.score(2) < 0.95  # strictly T_max < 1


def test_bandit_ucb_and_thompson_favor_accepted_peers() -> None:
    for mode in ("ucb", "thompson"):
        b = BanditSelector(0, mode=mode, pool_size=12, k_select=3, n_explore=0, select_seed=400)
        for _ in range(15):
            b.update_reward(1, True, 0.95)
            b.update_reward(2, True, 0.90)
            b.update_reward(3, True, 0.85)
            for bad in (4, 5, 6, 7):
                b.update_reward(bad, False, 0.0)
        chosen = set(b.select([1, 2, 3, 4, 5, 6, 7], round_idx=10))
        assert chosen == {1, 2, 3}


def test_k_of_n_alarm_ttl_dedup_and_quarantine() -> None:
    agg = CollaborativeAlarmAggregator(k_required=2, ttl_us=250_000)
    assert agg.ingest(AlarmVote("a1", 1, 10, 0, 0, 300_000, True))[1] == "ttl_expired"
    assert agg.ingest(AlarmVote("a2", 1, 11, 0, 0, 10_000, True), quarantined={11})[1] == "quarantined_sender"
    assert agg.ingest(AlarmVote("a3", 1, 12, 0, 0, 10_000, True))[0] is True
    assert agg.ingest(AlarmVote("a4", 1, 12, 0, 0, 15_000, True))[1] == "duplicate_vote"
    # Only 1 valid positive vote -> not confirmed yet
    assert agg.evaluate_window(1)[0] is False
    assert agg.ingest(AlarmVote("a5", 1, 13, 0, 0, 20_000, True))[0] is True
    assert agg.evaluate_window(1)[0] is True
