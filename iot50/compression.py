"""Data-free shared pruning masks (dense, random, ERK-like, SynFlow) and Top-K + int8 + Error Feedback codec."""
from __future__ import annotations

import hashlib
import math
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

from .numpy_ae import layer_keys
from .rng_streams import MASK_INIT, rng

HEADER_BYTES = 32  # type/mask_id/round/scale/k/n_active metadata


def _mask_weight_budget(state: Dict[str, np.ndarray], target_active: int) -> Tuple[List[str], List[str], int]:
    keys = sorted(state.keys())
    w_keys = [k for k in keys if k.endswith(".weight")]
    b_keys = [k for k in keys if k.endswith(".bias")]
    n_bias = sum(int(state[k].size) for k in b_keys)
    w_budget = max(1, int(target_active) - n_bias)
    w_total = sum(int(state[k].size) for k in w_keys)
    return w_keys, b_keys, min(w_budget, w_total)


def make_shared_mask(
    mask_type: str,
    init_state: Dict[str, np.ndarray],
    target_active: int = 10_000,
    mask_seed: int = 900,
) -> Tuple[Dict[str, np.ndarray], dict]:
    """Generate a deterministic, data-free shared pruning mask identical on every device.

    Supported `mask_type`:
    - `dense`: all parameters active (15,128).
    - `random_uniform`: uniform random pruning across weight matrices (biases dense).
    - `erk_like`: bottleneck dense (100%), mid layers ~85%, outer layers sparser (~56%).
    - `synflow`: data-free SynFlow saliency |W| * dR/d|W| on all-ones input using `init_state`.
    """
    mtype = str(mask_type).lower()
    keys = sorted(init_state.keys())
    w_keys, b_keys, w_budget = _mask_weight_budget(init_state, target_active)
    mask: Dict[str, np.ndarray] = {k: np.ones_like(init_state[k], dtype=np.float32) for k in keys}

    if mtype == "dense":
        pass
    elif mtype == "random_uniform":
        total_w = sum(int(init_state[k].size) for k in w_keys)
        g = rng(mask_seed, MASK_INIT, target_active, 1, 0)
        flat_idx = g.choice(total_w, size=w_budget, replace=False)
        flat_mask = np.zeros(total_w, dtype=np.float32)
        flat_mask[flat_idx] = 1.0
        off = 0
        for k in w_keys:
            sz = int(init_state[k].size)
            mask[k] = flat_mask[off : off + sz].reshape(init_state[k].shape)
            off += sz
    elif mtype == "erk_like":
        # Sort layers by size: keep smallest (bottleneck) 100%, middle 85%, outer gets remaining
        sized = sorted([(int(init_state[k].size), k) for k in w_keys])
        remaining = w_budget
        g = rng(mask_seed, MASK_INIT, target_active, 2, 0)
        alloc: Dict[str, int] = {}
        n_w = len(sized)
        for rank, (sz, k) in enumerate(sized):
            if rank < 2:
                # 32-8 and 8-32 bottleneck layers: 100% dense
                keep = min(sz, remaining)
            elif rank < n_w - 2:
                # 64-32 and 32-64 intermediate layers: ~85% density
                keep = min(int(round(0.85 * sz)), remaining)
            else:
                # Split remaining evenly across the two symmetric outer layers (80-64 & 64-80)
                layers_left = n_w - rank
                keep = min(sz, remaining // layers_left if layers_left > 1 else remaining)
            alloc[k] = max(1, keep)
            remaining = max(0, remaining - alloc[k])
        for k in w_keys:
            sz = int(init_state[k].size)
            keep = min(sz, alloc[k])
            flat = np.zeros(sz, dtype=np.float32)
            flat[g.choice(sz, size=keep, replace=False)] = 1.0
            mask[k] = flat.reshape(init_state[k].shape)
    elif mtype == "synflow":
        # Data-free SynFlow: linear network with |W| and all-ones input -> R = sum(out)
        n_layers = len(w_keys)
        in_dim = int(init_state[w_keys[0]].shape[1])
        # Build ordered layer keys net.0, net.2, ...
        ordered_w = [f"net.{2 * i}.weight" for i in range(n_layers)]
        abs_w = [np.abs(init_state[wk]).astype(np.float64) for wk in ordered_w]
        acts = [np.ones((1, in_dim), dtype=np.float64)]
        for W in abs_w:
            acts.append(acts[-1] @ W.T)
        delta = np.ones_like(acts[-1], dtype=np.float64)
        scores_parts: List[np.ndarray] = []
        scores_map: Dict[str, np.ndarray] = {}
        for i in range(n_layers - 1, -1, -1):
            grad_w = delta.T @ acts[i]
            sc = (abs_w[i] * grad_w).astype(np.float64)
            scores_map[ordered_w[i]] = sc
            if i > 0:
                delta = delta @ abs_w[i]
        all_scores = np.concatenate([scores_map[k].ravel() for k in w_keys])
        # Deterministic top-k selection
        order = np.argsort(-all_scores, kind="mergesort")
        flat_mask = np.zeros(all_scores.size, dtype=np.float32)
        flat_mask[order[:w_budget]] = 1.0
        off = 0
        for k in w_keys:
            sz = int(init_state[k].size)
            mask[k] = flat_mask[off : off + sz].reshape(init_state[k].shape)
            off += sz
    else:
        raise ValueError(f"Unknown mask_type: {mask_type}")

    active_total = int(sum(int((mask[k] > 0.5).sum()) for k in keys))
    per_layer = {
        k: {
            "active": int((mask[k] > 0.5).sum()),
            "total": int(mask[k].size),
            "density": round(float((mask[k] > 0.5).mean()), 4),
        }
        for k in keys
    }
    digest = hashlib.sha256(
        b"".join(np.ascontiguousarray(mask[k] > 0.5, dtype=np.uint8).tobytes() for k in keys)
    ).hexdigest()
    meta = {
        "mask_type": mtype,
        "mask_sha256": digest,
        "total_params": int(sum(int(mask[k].size) for k in keys)),
        "active_params": active_total,
        "density": round(active_total / max(sum(int(mask[k].size) for k in keys), 1), 4),
        "per_layer": per_layer,
    }
    return mask, meta


class ErrorFeedbackCodec:
    """Shared-mask Top-K + symmetric int8 + bitmap encoding with optional Error Feedback."""

    def __init__(
        self,
        mask: Dict[str, np.ndarray],
        topk_ratio: float = 0.10,
        error_feedback: bool = True,
        dense_fp32: bool = False,
        header_bytes: int = HEADER_BYTES,
    ):
        self.keys = sorted(mask.keys())
        self.shapes = {k: tuple(int(s) for s in mask[k].shape) for k in self.keys}
        self.mask_flat = np.concatenate([mask[k].ravel() > 0.5 for k in self.keys])
        self.active_indices = np.flatnonzero(self.mask_flat).astype(np.int64)
        self.n_total = int(self.mask_flat.size)
        self.n_active = int(self.active_indices.size)
        self.topk_ratio = float(topk_ratio)
        self.k = max(1, min(self.n_active, int(round(self.topk_ratio * self.n_active))))
        self.error_feedback = bool(error_feedback)
        self.dense_fp32 = bool(dense_fp32)
        self.header_bytes = int(header_bytes)
        self.bitmap_bytes = int(math.ceil(self.n_active / 8.0))
        self.residual = np.zeros(self.n_active, dtype=np.float32)

    def reset_residual(self) -> None:
        self.residual.fill(0.0)

    def _state_to_active(self, state: Dict[str, np.ndarray]) -> np.ndarray:
        flat = np.concatenate([np.ascontiguousarray(state[k], dtype=np.float32).ravel() for k in self.keys])
        return flat[self.active_indices]

    def active_delta_to_state(self, delta_active: np.ndarray, base_state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        flat = np.concatenate([np.ascontiguousarray(base_state[k], dtype=np.float32).ravel() for k in self.keys])
        flat[self.active_indices] = flat[self.active_indices] + delta_active.astype(np.float32)
        out: Dict[str, np.ndarray] = {}
        off = 0
        for k in self.keys:
            sz = int(np.prod(self.shapes[k]))
            out[k] = flat[off : off + sz].reshape(self.shapes[k]).copy()
            off += sz
        return out

    def encode_delta(self, w_curr: Dict[str, np.ndarray], w_base: Dict[str, np.ndarray]) -> Tuple[bytes, dict]:
        """Encode `(w_curr - w_base)` into compact bytes and update local error-feedback residual."""
        dense_bytes = self.n_total * 4
        if self.dense_fp32:
            flat_d = np.concatenate([
                (np.ascontiguousarray(w_curr[k], dtype=np.float32) - np.ascontiguousarray(w_base[k], dtype=np.float32)).ravel()
                for k in self.keys
            ])
            blob = flat_d.astype(np.float32).tobytes(order="C")
            return blob, {
                "codec": "dense_fp32",
                "wire_bytes": len(blob),
                "payload_bytes_no_hdr": len(blob),
                "dense_fp32_bytes": dense_bytes,
                "compression_ratio": round(dense_bytes / max(len(blob), 1), 3),
                "uint16_equiv_bytes": len(blob),
                "k": self.n_total,
                "n_active": self.n_active,
                "residual_norm": 0.0,
                "num_frags_1200": int(math.ceil(len(blob) / 1200.0)),
            }

        delta_active = self._state_to_active(w_curr) - self._state_to_active(w_base)
        u = delta_active + self.residual if self.error_feedback else delta_active

        # Select top-k indices by absolute magnitude (mergesort for determinism)
        abs_u = np.abs(u)
        if self.k >= self.n_active:
            sel = np.arange(self.n_active, dtype=np.int64)
        else:
            order = np.argsort(-abs_u, kind="mergesort")
            sel = np.sort(order[: self.k])

        vals = u[sel]
        max_abs = float(np.max(np.abs(vals))) if vals.size > 0 else 0.0
        scale = float(max_abs / 127.0) if max_abs > 1e-12 else 1.0
        q_vals = np.clip(np.round(vals / scale), -127, 127).astype(np.int8)

        # Pack bitmap (1 bit per active mask entry) + int8 values (ordered by sel) + FP32 scale
        bm_bits = np.zeros(self.n_active, dtype=np.uint8)
        bm_bits[sel] = 1
        bm_bytes = np.packbits(bm_bits, bitorder="little").tobytes()
        scale_bytes = struct.pack("<f", scale)
        hdr = struct.pack("<IIII", self.n_active, int(sel.size), self.bitmap_bytes, 1 if self.error_feedback else 0)
        hdr_padded = hdr + b"\x00" * max(0, self.header_bytes - len(hdr))
        blob = hdr_padded + bm_bytes + q_vals.tobytes(order="C") + scale_bytes

        # Update residual e_{t+1} = u - dequant(encoded)
        dequant_full = np.zeros(self.n_active, dtype=np.float32)
        dequant_full[sel] = q_vals.astype(np.float32) * np.float32(scale)
        if self.error_feedback:
            self.residual = (u - dequant_full).astype(np.float32)
        else:
            self.residual.fill(0.0)

        uint16_equiv = self.header_bytes + int(sel.size) * 3 + 4  # 2B idx + 1B int8
        return blob, {
            "codec": "mask_topk_int8_bitmap" + ("_ef" if self.error_feedback else ""),
            "wire_bytes": len(blob),
            "payload_bytes_no_hdr": len(blob) - self.header_bytes,
            "dense_fp32_bytes": dense_bytes,
            "compression_ratio": round(dense_bytes / max(len(blob), 1), 3),
            "uint16_equiv_bytes": uint16_equiv,
            "uint16_equiv_ratio": round(dense_bytes / max(uint16_equiv, 1), 3),
            "k": int(sel.size),
            "n_active": self.n_active,
            "residual_norm": round(float(np.linalg.norm(self.residual)), 6),
            "num_frags_1200": int(math.ceil(len(blob) / 1200.0)),
        }

    def decode_delta_to_state(self, blob: bytes, w_base: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Decode compressed update packet relative to `w_base`."""
        if self.dense_fp32:
            flat_d = np.frombuffer(blob, dtype=np.float32).copy()
            flat_b = np.concatenate([np.ascontiguousarray(w_base[k], dtype=np.float32).ravel() for k in self.keys])
            flat_out = flat_b + flat_d
            out: Dict[str, np.ndarray] = {}
            off = 0
            for k in self.keys:
                sz = int(np.prod(self.shapes[k]))
                out[k] = flat_out[off : off + sz].reshape(self.shapes[k]).copy()
                off += sz
            return out

        n_active, k_cnt, bm_len, _ = struct.unpack("<IIII", blob[:16])
        off = self.header_bytes
        bm_bytes = blob[off : off + bm_len]
        off += bm_len
        q_bytes = blob[off : off + k_cnt]
        off += k_cnt
        (scale,) = struct.unpack("<f", blob[off : off + 4])

        bm_bits = np.unpackbits(np.frombuffer(bm_bytes, dtype=np.uint8), bitorder="little")[:n_active]
        sel = np.flatnonzero(bm_bits)
        q_vals = np.frombuffer(q_bytes, dtype=np.int8)
        dequant = np.zeros(self.n_active, dtype=np.float32)
        dequant[sel] = q_vals.astype(np.float32) * np.float32(scale)
        return self.active_delta_to_state(dequant, w_base)
