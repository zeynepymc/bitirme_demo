"""Tests for data-free shared masks, >=21x bitmap+int8 compression, error feedback, 90KB cap, and 512KB budget."""
from __future__ import annotations

import numpy as np

from iot50.compression import ErrorFeedbackCodec, make_shared_mask
from iot50.memory import LIMIT_512_KIB, compute_512kb_budget
from iot50.numpy_ae import create_initial_weights
from iot50.transport import BoundedReassemblyBuffer, MessageFragment, frag_checksum


def test_shared_masks_are_deterministic_data_free_and_10k_active() -> None:
    w0 = create_initial_weights(42, input_dim=80)
    for mtype in ("random_uniform", "erk_like", "synflow"):
        m1, meta1 = make_shared_mask(mtype, w0, target_active=10_000, mask_seed=900)
        m2, meta2 = make_shared_mask(mtype, w0, target_active=10_000, mask_seed=900)
        assert meta1["mask_sha256"] == meta2["mask_sha256"]
        assert abs(meta1["active_params"] - 10_000) <= 5
        if mtype == "erk_like":
            # Bottleneck (net.4: 32->8, net.6: 8->32) must be 100% dense
            assert meta1["per_layer"]["net.4.weight"]["density"] == 1.0
            assert meta1["per_layer"]["net.6.weight"]["density"] == 1.0


def test_compression_exceeds_21x_and_error_feedback_recovers_small_updates() -> None:
    w0 = create_initial_weights(42, input_dim=80)
    mask, _ = make_shared_mask("erk_like", w0, target_active=10_000, mask_seed=900)
    codec_ef = ErrorFeedbackCodec(mask, topk_ratio=0.10, error_feedback=True)

    # Small uniform step applied across 5 rounds
    w_curr = {k: (v + np.float32(0.01) * mask[k]).astype(np.float32) for k, v in w0.items()}
    blob, info = codec_ef.encode_delta(w_curr, w0)
    assert info["compression_ratio"] >= 21.0, f"Expected >=21x, got {info['compression_ratio']}"
    assert info["num_frags_1200"] == 2
    assert info["residual_norm"] > 0.0

    # Roundtrip decode
    w_dec = codec_ef.decode_delta_to_state(blob, w0)
    assert all(np.isfinite(v).all() for v in w_dec.values())

    # After encoding zero delta on round 2, error feedback still emits buffered residual!
    blob2, info2 = codec_ef.encode_delta(w0, w0)
    w_dec2 = codec_ef.decode_delta_to_state(blob2, w0)
    diff_norm = sum(float(np.sum((w_dec2[k] - w0[k]) ** 2)) for k in w0) ** 0.5
    assert diff_norm > 0.0


def test_bounded_reassembly_buffer_enforces_90kib_hard_cap() -> None:
    cap = 92_160
    buf = BoundedReassemblyBuffer(ttl_us=250_000, max_bytes=cap)
    # Send partial 50-frag messages from 5 different senders (far exceeding 90 KiB if unbounded)
    payload = b"x" * 1200
    cs = frag_checksum(payload)
    for src in range(5):
        for fi in range(30):
            buf.push(MessageFragment(f"m{src}", 0, 0, src, 99, fi, 51, 0, 1000 + fi, payload, cs))
    assert buf.peak_bytes <= cap
    assert buf.evict_count > 0


def test_512kb_budget_all_optimizers_fit_with_90kib_buffer() -> None:
    for opt in ("adam", "sgd_momentum", "sgd"):
        b = compute_512kb_budget(optimizer=opt, error_feedback=True, reassembly_cap_bytes=92_160, batch_size=32, n_peers=50)
        assert b["within_512kib"] is True, f"{opt} exceeded 512 KiB: {b}"
        assert b["overall_peak_bytes"] <= LIMIT_512_KIB
