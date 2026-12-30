"""Unit tests for Sleeper, behavior-change detection, Low-and-Slow, Sybil + low_trust_budget,
cold-start, train-only robust normalization, scalable trace, and new CLI flags.
"""
from __future__ import annotations

import numpy as np

from iot50.attacks import corrupt_published_weights
from iot50.cli import build_parser
from iot50.defense import DefenseConfig, aggregate_and_validate_round
from iot50.hetero_data import apply_device_train_robust_norm, make_synthetic_fleet
from iot50.net_trace import make_trace_scaled
from iot50.numpy_ae import NumPyAutoencoder, create_initial_weights
from iot50.simulator import run_50dev_experiment
from iot50.trust_bandit import TrustManager


def test_behavior_shift_triggers_on_high_trust_shock_not_stable_peer() -> None:
    tm = TrustManager(
        t_init=0.25,
        eta_up=0.18,
        eta_down=0.45,
        quarantine_enter=0.20,
        quarantine_exit=0.26,
        enable_drift_detection=True,
        drift_window=3,
        drift_delta_thresh=0.25,
        drift_high_trust_min=0.35,
        drift_penalty_mult=1.65,
    )
    # Peer 1 builds high trust honestly over 4 rounds
    for r in range(4):
        tm.update(1, 0.95, round_idx=r)
    assert tm.score(1) > 0.50
    assert len(tm.drift_events) == 0

    # Peer 1 stays honest -> no drift alert
    tm.update(1, 0.90, round_idx=4)
    assert len(tm.drift_events) == 0

    # Peer 1 suddenly flips malicious -> sharp delta_e triggers behavior_shift and rapid drop
    prev = tm.score(1)
    s_after, is_q = tm.update(1, 0.05, round_idx=5)
    assert len(tm.drift_events) == 1
    assert tm.drift_events[0]["event"] == "behavior_shift"
    assert tm.drift_events[0]["delta_e"] >= 0.25
    assert s_after < prev * 0.55

    # Ensure accelerated drop is strictly sharper than drift_detection=False
    tm_no_drift = TrustManager(
        t_init=0.25,
        eta_up=0.18,
        eta_down=0.45,
        quarantine_enter=0.20,
        quarantine_exit=0.26,
        enable_drift_detection=False,
    )
    for r in range(4):
        tm_no_drift.update(1, 0.95, round_idx=r)
    tm_no_drift.update(1, 0.90, round_idx=4)
    s_after_no_drift, _ = tm_no_drift.update(1, 0.05, round_idx=5)
    assert s_after < s_after_no_drift

    # Quarantine & forgiveness cycle
    while not is_q:
        _, is_q = tm.update(1, 0.05, round_idx=6)
    assert tm.is_quarantined(1)
    for r in range(7, 25):
        s_rec, q_now = tm.update(1, 0.95, round_idx=r)
        if not q_now:
            assert s_rec >= 0.26
            break
    assert not tm.is_quarantined(1)


def test_low_trust_budget_caps_mixed_and_low_only_weight_share() -> None:
    manifest, bundle = make_synthetic_fleet(n_devices=5, data_seed=55, input_dim=80, n_train=64, n_eval=32)
    w0 = create_initial_weights(42, input_dim=80)
    tpl = NumPyAutoencoder(input_dim=80)
    tpl.load_state(w0)
    val_x = bundle[manifest[0]["device_id"]]["accept_val"]

    # Slightly perturbed honest-looking peers (pass single val)
    def _small_shift(scale: float):
        return {k: (v + np.float32(scale)).astype(np.float32) for k, v in w0.items()}

    peers = [(1, _small_shift(1e-4)), (2, _small_shift(1.5e-4)), (3, _small_shift(2e-4)), (4, _small_shift(2.5e-4))]
    cfg = DefenseConfig(
        use_clip=True,
        use_cosine=False,
        use_single_val=True,
        rel_tol=1.0,
        use_trimmed_mean=False,
        use_trust=True,
        use_combined_val=False,
        use_low_trust_budget=True,
        low_trust_threshold=0.30,
        low_trust_max_share=0.20,
        total_ext_weight=0.15,
    )
    # Mixed: 1 high-trust peer (0.80) + 3 low-trust newcomers (0.25 each -> raw share 0.75/1.55 = 48.4%)
    ok, _, _, rsum = aggregate_and_validate_round(
        w_base=w0,
        w_prev_round=None,
        incoming_peers=peers,
        model_tpl=tpl,
        accept_val_x=val_x,
        cfg=cfg,
        trust_scores={1: 0.80, 2: 0.25, 3: 0.25, 4: 0.25},
        quarantined=set(),
    )
    assert ok is True
    assert rsum["low_trust_count"] == 3
    assert rsum["low_trust_budget_applied"] is True
    assert rsum["low_trust_share_after"] <= 0.2001

    # Low-trust-only: all peers have trust 0.20 -> ext_w itself must shrink to 0.15 * 0.20 = 0.03
    ok2, _, _, rsum2 = aggregate_and_validate_round(
        w_base=w0,
        w_prev_round=None,
        incoming_peers=peers,
        model_tpl=tpl,
        accept_val_x=val_x,
        cfg=cfg,
        trust_scores={1: 0.20, 2: 0.20, 3: 0.20, 4: 0.20},
        quarantined=set(),
    )
    assert ok2 is True
    assert rsum2["low_trust_budget_applied"] is True
    assert abs(rsum2["ext_weight"] - 0.03) < 1e-6


def test_train_only_robust_norm_zero_test_leakage() -> None:
    manifest, bundle = make_synthetic_fleet(n_devices=4, data_seed=19, input_dim=80, n_train=64, n_eval=32)
    bundle_mut = {d: {k: v.copy() for k, v in sp.items()} for d, sp in bundle.items()}
    # Massively corrupt ONLY test_benign and test_attack
    for d in bundle_mut:
        bundle_mut[d]["test_benign"] = bundle_mut[d]["test_benign"] * 500.0 + 1000.0
        bundle_mut[d]["test_attack"] = bundle_mut[d]["test_attack"] * 500.0 - 1000.0

    norm_a = apply_device_train_robust_norm(manifest, bundle, mode="device_robust_asinh", iqr_floor=1.0)
    norm_b = apply_device_train_robust_norm(manifest, bundle_mut, mode="device_robust_asinh", iqr_floor=1.0)

    for d in bundle:
        np.testing.assert_array_equal(norm_a[d]["train"], norm_b[d]["train"])
        np.testing.assert_array_equal(norm_a[d]["dev"], norm_b[d]["dev"])
        np.testing.assert_array_equal(norm_a[d]["cal"], norm_b[d]["cal"])
        assert np.all(np.isfinite(norm_a[d]["test_benign"]))
        assert float(np.max(np.abs(norm_b[d]["test_benign"]))) < 20.0


def test_sleeper_low_slow_sybil_and_cold_start_simulator() -> None:
    manifest, bundle = make_synthetic_fleet(n_devices=12, data_seed=77, input_dim=80, n_train=96, n_eval=48)
    trace = make_trace_scaled(
        777, n=12, rounds=8,
        cfg={"area": 100.0, "range": 90.0, "step": 2.0, "frags": 2, "p_loss": 0.0, "mean_delay": 0.01, "scale_area": False},
        include_positions=True,
    )
    assert len(trace["round_records"][0]["positions"]) == 12
    trace_dup = make_trace_scaled(
        777, n=12, rounds=8,
        cfg={"area": 100.0, "range": 90.0, "step": 2.0, "frags": 2, "p_loss": 0.0, "mean_delay": 0.01, "scale_area": False},
        include_positions=True,
    )
    assert trace["round_records"][0]["positions"] == trace_dup["round_records"][0]["positions"]

    # Sleeper: honest rounds 0..2, attack rounds 3..7
    r_sl = run_50dev_experiment(
        manifest, bundle, trace, rounds=8,
        attack_type="sleeper", attacker_ratio=0.25,
        sleeper_activate_round=3,
        defense_cfg=DefenseConfig(cos_min=0.0, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05),
        quarantine_enter=0.22, quarantine_exit=0.27,
        record_round_history=True,
    )
    assert len(r_sl["round_history"]) == 8
    assert r_sl["round_history"][1]["attack_active"] is False
    assert r_sl["round_history"][4]["attack_active"] is True
    assert r_sl["n_attackers"] == 3

    # Low-and-slow
    r_ls = run_50dev_experiment(
        manifest, bundle, trace, rounds=5,
        attack_type="low_and_slow", attacker_ratio=0.25,
        record_round_history=True,
    )
    assert r_ls["attack_type"] == "low_and_slow"
    assert len(r_ls["round_history"]) == 5

    # Sybil + low_trust_budget
    r_syb = run_50dev_experiment(
        manifest, bundle, trace, rounds=5,
        attack_type="sybil", attacker_ratio=0.25,
        sybil_rotate_ids=True,
        defense_cfg=DefenseConfig(use_low_trust_budget=True, low_trust_max_share=0.20),
        record_round_history=True,
    )
    assert r_syb["low_trust_budget_hits_total"] >= 0
    assert r_syb["attack_type"] == "sybil"

    # Cold start (2 of 12 devices join at round 3)
    r_cs = run_50dev_experiment(
        manifest, bundle, trace, rounds=6,
        attack_type="none", attacker_ratio=0.0,
        cold_start_ratio=0.17, cold_start_join_round=3,
        record_round_history=True,
    )
    assert r_cs["cold_start_count"] == 2
    assert r_cs["round_history"][0]["active_devices"] == 10
    assert r_cs["round_history"][4]["active_devices"] == 12
    assert r_cs["round_history"][4]["cold_start_dev_mse"] is not None


def test_corrupt_published_weights_sleeper_and_low_slow() -> None:
    w0 = create_initial_weights(1, input_dim=80)
    k0 = sorted(w0.keys())[0]
    w_hon = {k: (v + np.float32(0.1)).astype(np.float32) for k, v in w0.items()}
    # Before activation round -> unchanged
    out_pre = corrupt_published_weights("sleeper", w_hon, w0, [w_hon], round_idx=1, sleeper_activate_round=3)
    np.testing.assert_array_equal(out_pre[k0], w_hon[k0])
    # At activation round -> corrupted
    out_on = corrupt_published_weights("sleeper", w_hon, w0, [w_hon], round_idx=3, sleeper_activate_round=3)
    assert not np.allclose(out_on[k0], w_hon[k0])
    # After deactivation round -> honest again
    out_off = corrupt_published_weights("sleeper", w_hon, w0, [w_hon], round_idx=7, sleeper_activate_round=3, sleeper_deactivate_round=7)
    np.testing.assert_array_equal(out_off[k0], w_hon[k0])
    # Low-and-slow drifts mildly relative to sign_flip
    out_ls = corrupt_published_weights("low_and_slow", w_hon, w0, [w_hon], round_idx=0, low_slow_alpha=0.5)
    out_sf = corrupt_published_weights("sign_flip", w_hon, w0, [w_hon], strength=5.0)
    assert float(np.linalg.norm(out_ls[k0] - w_hon[k0])) < float(np.linalg.norm(out_sf[k0] - w_hon[k0]))


def test_cli_new_scenario_flags_parse() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "run-docker-mesh",
        "--rounds", "8",
        "--attack-type", "sleeper",
        "--attacker-ratio", "0.30",
        "--sleeper-activate-round", "3",
        "--sleeper-deactivate-round", "7",
        "--low-trust-budget",
        "--low-trust-max-share", "0.20",
        "--defense-off",
        "--progress-file", "/results/live.json",
    ])
    assert args.attack_type == "sleeper"
    assert args.sleeper_activate_round == 3
    assert args.sleeper_deactivate_round == 7
    assert args.low_trust_budget is True
    assert args.low_trust_max_share == 0.20
    assert args.defense_off is True
    assert args.progress_file == "/results/live.json"


def test_dashboard_http_endpoints_return_200() -> None:
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from dashboard.server import make_handler

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for path in ("/", "/static/styles.css", "/static/app.js", "/api/scenarios", "/api/docker/status"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                assert resp.status == 200
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/scenarios", timeout=5) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
            assert len(doc["scenarios"]) == 6
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)

