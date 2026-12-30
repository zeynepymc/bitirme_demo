"""Unit tests for P1 attack-enabled HTTP mesh coordinator, WorkerState telemetry, SRS-ICI-02, and CLI flags."""
from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer
from typing import List, Tuple

from iot50.cli import build_parser
from iot50.container_worker import WorkerState, make_handler
from iot50.hetero_data import make_synthetic_fleet
from iot50.local_50proc_runner import _run_coordinator_over_urls


def _start_synthetic_http_workers(n: int = 6) -> Tuple[List[dict], List[str], List[ThreadingHTTPServer], List[threading.Thread]]:
    manifest, bundle = make_synthetic_fleet(n_devices=n, data_seed=123, input_dim=80, n_train=96, n_eval=48)
    servers: List[ThreadingHTTPServer] = []
    threads: List[threading.Thread] = []
    urls: List[str] = []
    for entry in manifest:
        st = WorkerState()
        st.device_idx = int(entry["device_idx"])
        st.device_id = str(entry["device_id"])
        st.profile = {
            "profile": entry["profile"],
            "p_wake": entry["p_wake"],
            "local_epochs": 1,
            "batch_size": 32,
        }
        sp = bundle[entry["device_id"]]
        st.splits = {k: v.copy() for k, v in sp.items()}
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(st))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        servers.append(srv)
        threads.append(th)
        urls.append(f"http://127.0.0.1:{port}")
    return manifest, urls, servers, threads


def test_worker_state_quarantine_config_and_srs_ici_02() -> None:
    manifest, bundle = make_synthetic_fleet(n_devices=1, data_seed=9, input_dim=80, n_train=64, n_eval=32)
    entry = manifest[0]
    st = WorkerState()
    st.device_idx = 0
    st.device_id = entry["device_id"]
    st.splits = {k: v.copy() for k, v in bundle[entry["device_id"]].items()}

    from iot50.container_worker import _np_to_b64
    from iot50.numpy_ae import create_initial_weights

    w0 = create_initial_weights(42, input_dim=80)
    res = st.init_worker({
        "init_weights": _np_to_b64(w0),
        "quarantine_enter": 0.19,
        "quarantine_exit": 0.25,
    })
    assert res["ok"] is True
    assert st.trust.quarantine_enter == 0.19
    assert st.trust.quarantine_exit == 0.25
    # SRS-ICI-02: WorkerState must never store attacker_ids or test labels in defense/trust state
    assert not hasattr(st, "attacker_ids")
    assert not hasattr(st, "atk_idxs")

    tr = st.train_and_publish({"round_idx": 0, "return_post_state": True})
    assert "post_b64" in tr and "delta_b64" in tr and "base_b64" in tr
    tr_no_post = st.train_and_publish({"round_idx": 1, "return_post_state": False})
    assert "post_b64" not in tr_no_post


def test_coordinator_http_mesh_attacks_and_alarm() -> None:
    manifest, urls, servers, threads = _start_synthetic_http_workers(n=6)
    try:
        for atk, ratio in [("none", 0.0), ("sign_flip", 0.33), ("alie", 0.33), ("collusion_borderline", 0.33)]:
            res = _run_coordinator_over_urls(
                urls=urls,
                manifest=manifest,
                rounds=3,
                attack_type=atk,
                attacker_ratio=ratio,
                defense_cfg={"cos_min": -0.10, "clip_tau": 6.0, "rel_tol": 0.05, "combined_rel_tol": 0.05},
                quarantine_enter=0.18,
                quarantine_exit=0.23,
                run_alarm=True,
                alarm_k=3,
            )
            assert res["n_devices"] == 6
            assert res["attack_type"] == atk
            assert res["honest_overall"]
            assert len(res["alarm_summary"]) == 3  # k = 2, 3, 4
            assert res["max_peak_reassembly_bytes"] <= 92_160
            if ratio > 0.0:
                assert res["n_attackers"] == 2
                assert res["attacker_reject_rate"] is not None
                assert 0.0 <= res["attacker_reject_rate"] <= 1.0
            else:
                assert res["n_attackers"] == 0
                assert res["attacker_reject_rate"] is None
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        for th in threads:
            th.join(timeout=2.0)


def test_cli_attack_flags_parse() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "run-docker-mesh",
        "--rounds", "5",
        "--attack-type", "sign_flip",
        "--attacker-ratio", "0.30",
        "--cos-min", "-0.10",
        "--clip-tau", "10.0",
        "--rel-tol", "0.05",
        "--combined-rel-tol", "0.05",
        "--quarantine-enter", "0.19",
        "--quarantine-exit", "0.24",
        "--alarm-k", "3",
    ])
    assert args.attack_type == "sign_flip"
    assert args.attacker_ratio == 0.30
    assert args.cos_min == -0.10
    assert args.clip_tau == 10.0
    assert args.rel_tol == 0.05
    assert args.combined_rel_tol == 0.05
    assert args.quarantine_enter == 0.19
    assert args.quarantine_exit == 0.24
    assert args.alarm_k == 3
