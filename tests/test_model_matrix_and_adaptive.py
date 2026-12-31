"""Tests for 6-way model components (tanh, xavier, signed_log_robust_clip8), soft non-IID trust,
ResourceAwareScheduler (priority, single-writer guard, WAITING/ACTIVE), and new dashboard endpoints.
"""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

from dashboard.server import make_handler
from iot50.adaptive_scheduler import ResourceAwareScheduler
from iot50.defense import DefenseConfig, aggregate_and_validate_round
from iot50.hetero_data import apply_device_train_robust_norm, make_synthetic_fleet
from iot50.memory import LIMIT_512_KIB
from iot50.numpy_ae import NumPyAutoencoder, create_initial_weights, state_sha256


def test_tanh_gradient_matches_finite_difference_and_xavier_zero_bias() -> None:
    w0 = create_initial_weights(495, input_dim=80, init_mode="xavier_uniform")
    assert all(np.all(v == 0.0) for k, v in w0.items() if k.endswith(".bias"))

    ae = NumPyAutoencoder(input_dim=80, activation="tanh", optimizer="sgd", lr=0.03)
    ae.load_state(w0)
    X = np.random.default_rng(11).normal(0.0, 0.5, size=(12, 80)).astype(np.float32)
    recon, cache = ae.forward_with_cache(X)
    grads, _ = ae.backward(X, recon, cache)

    # Check central finite difference on 5 representative entries of net.0.weight and net.4.bias
    eps = 1e-3
    for key, idx in [("net.0.weight", (0, 0)), ("net.4.weight", (1, 3)), ("net.4.bias", (2,))]:
        st_p = ae.get_state()
        st_m = ae.get_state()
        st_p[key][idx] += eps
        st_m[key][idx] -= eps
        ae.load_state(st_p)
        lp = ae.mse_loss(X)
        ae.load_state(st_m)
        lm = ae.mse_loss(X)
        ae.load_state(w0)
        fd = (lp - lm) / (2.0 * eps)
        an = float(grads[key][idx])
        assert abs(fd - an) < 2e-3, f"Grad mismatch at {key}{idx}: fd={fd}, an={an}"


def test_signed_log_robust_clip8_train_only_no_test_leakage() -> None:
    manifest, bundle = make_synthetic_fleet(n_devices=2, data_seed=77)
    d0 = manifest[0]["device_id"]
    out_a = apply_device_train_robust_norm(manifest, bundle, mode="signed_log_robust_clip8")

    # Mutate test_benign dramatically — train/dev/cal MUST stay identical
    bundle_mut = {d: {k: v.copy() for k, v in sp.items()} for d, sp in bundle.items()}
    bundle_mut[d0]["test_benign"] = bundle_mut[d0]["test_benign"] * 5000.0 + 1e5
    out_b = apply_device_train_robust_norm(manifest, bundle_mut, mode="signed_log_robust_clip8")

    for split in ("train", "dev", "cal"):
        np.testing.assert_allclose(out_a[d0][split], out_b[d0][split], atol=0.0)
    assert float(np.max(np.abs(out_b[d0]["test_benign"]))) <= 8.0 + 1e-6


def test_soft_noniid_evidence_separates_mild_from_hostile() -> None:
    w0 = create_initial_weights(42, input_dim=80)
    keys = sorted(w0.keys())
    # Construct unit reference direction v_ref = (w_base - w0)
    w_base = {k: (v + 0.05).astype(np.float32) for k, v in w0.items()}
    v_ref = np.concatenate([(w_base[k] - w0[k]).ravel() for k in keys])
    v_ref = v_ref / np.linalg.norm(v_ref)
    # Build orthogonal vector and give cos = -0.08 (mild non-IID, between -0.20 and 0.00)
    raw_orth = np.random.default_rng(19).normal(0.0, 1.0, size=v_ref.shape).astype(np.float32)
    raw_orth = raw_orth - float(np.dot(raw_orth, v_ref)) * v_ref
    raw_orth = raw_orth / np.linalg.norm(raw_orth)
    d_mild = -0.08 * v_ref + float(np.sqrt(1.0 - 0.08 ** 2)) * raw_orth
    d_mild = d_mild * 0.05
    w_mild_opp = {}
    off = 0
    for k in keys:
        sz = int(w_base[k].size)
        w_mild_opp[k] = (w_base[k] + d_mild[off : off + sz].reshape(w_base[k].shape)).astype(np.float32)
        off += sz
    w_hostile = {k: (v - 0.50).astype(np.float32) for k, v in w0.items()}    # cos = -1.0 (strongly hostile)

    tpl = NumPyAutoencoder(input_dim=80)
    X = np.random.default_rng(5).normal(0.0, 0.3, size=(32, 80)).astype(np.float32)
    cfg = DefenseConfig(
        cos_min=0.00, clip_tau=10.0, rel_tol=0.05, combined_rel_tol=0.05,
        use_soft_noniid_evidence=True, soft_rel_tol=0.35, soft_cos_hostile=-0.20, mild_reject_evidence=0.48,
    )
    _, _, per_peer, _ = aggregate_and_validate_round(w_base, w0, [(1, w_mild_opp), (2, w_hostile)], tpl, X, cfg)
    by_src = {p["src"]: p for p in per_peer}
    assert by_src[1]["accepted"] is False and by_src[1]["reason"] == "cosine_mild_noniid"
    assert by_src[2]["accepted"] is False and by_src[2]["reason"] == "cosine_hostile_reject"
    # Hostile gets strictly lower evidence than mild non-IID
    assert by_src[2]["evidence"] == 0.05
    assert by_src[1]["evidence"] == 0.48


def test_resource_aware_scheduler_priority_version_guard_and_waiting_resume() -> None:
    sched = ResourceAwareScheduler(mem_limit_bytes=LIMIT_512_KIB, soft_mem_bytes=420_000, queue_cap=32, k_base=6)
    ae = NumPyAutoencoder(input_dim=80)
    w0 = create_initial_weights(42, input_dim=80)
    ae.load_state(w0)

    # Heavy load: Priority 1 detect & Priority 2 alarm ALWAYS stay enabled, gossip k sheds down
    dec = sched.decide_budget(incoming_local_count=128, incoming_peers=12, current_ram_bytes=510_000, queue_depth=80, adaptive=True)
    assert dec["run_detect"] is True and dec["run_alarm"] is True
    assert dec["k_effective"] == 0 and dec["run_local_train"] is False

    # Single-writer atomic version guard prevents stale gossip overwrite
    pre_v = sched.model_version
    w_local = {k: (v + 0.01).astype(np.float32) for k, v in w0.items()}
    new_v = sched.commit_local_update(ae, w_local)
    assert new_v == pre_v + 1
    local_hash = state_sha256(ae.get_state())

    ok_g, reason, ver_after = sched.commit_gossip_update(ae, expected_base_version=pre_v, new_state=w0)
    assert ok_g is False and reason == "stale_base_rejected" and ver_after == new_v
    assert state_sha256(ae.get_state()) == local_hash

    # WAITING <-> ACTIVE lifecycle preserves model version and state
    s_wait = sched.pause_to_waiting()
    assert s_wait["status"] == "WAITING" and s_wait["model_version"] == new_v
    s_act = sched.inject_traffic_batch(n_events=8, n_peers=3, n_anomalies=1)
    assert s_act["status"] == "ACTIVE" and s_act["model_version"] >= new_v


def test_new_dashboard_api_endpoints_return_200() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for ep in ("/api/stream-state", "/api/model-comparison", "/api/false-rejection", "/api/load-matrix"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{ep}", timeout=3.0) as r:
                    assert r.status == 200
            except urllib.error.HTTPError as e:
                # 404 is allowed only for data JSONs if not yet generated; /api/stream-state MUST be 200
                assert ep != "/api/stream-state" and e.code == 404

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/stream-state",
            data=json.dumps({"action": "inject_traffic", "n_events": 8, "n_peers": 3}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as r:
            body = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and body["status"] == "ACTIVE"

        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/stream-state",
            data=json.dumps({"action": "pause_to_waiting"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=3.0) as r:
            body2 = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and body2["status"] == "WAITING"
    finally:
        srv.shutdown()
        srv.server_close()
