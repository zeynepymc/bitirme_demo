"""Standalone lightweight HTTP/JSON IoT worker (pure NumPy, ~35 MB RSS per container/process)."""
from __future__ import annotations

import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .compression import ErrorFeedbackCodec, make_shared_mask
from .defense import DefenseConfig, aggregate_and_validate_round
from .hetero_data import _load_one_npz
from .memory import current_process_rss_bytes
from .numpy_ae import NumPyAutoencoder, clone_state, state_sha256
from .transport import BoundedReassemblyBuffer, DEFAULT_REASSEMBLY_CAP_BYTES, MessageFragment, frag_checksum, fragment_payload
from .trust_bandit import BanditSelector, TrustManager


def _np_to_b64(state: Dict[str, np.ndarray]) -> dict:
    return {
        k: {
            "shape": list(v.shape),
            "data": base64.b64encode(np.ascontiguousarray(v, dtype=np.float32).tobytes()).decode("ascii"),
        }
        for k, v in sorted(state.items())
    }


def _b64_to_np(d: dict) -> Dict[str, np.ndarray]:
    return {
        k: np.frombuffer(base64.b64decode(v["data"]), dtype=np.float32).reshape(tuple(v["shape"])).copy()
        for k, v in sorted(d.items())
    }


class WorkerState:
    def __init__(self) -> None:
        self.device_idx = int(os.environ.get("DEVICE_IDX", "0"))
        self.device_id = os.environ.get("DEVICE_ID", f"iot_{self.device_idx:02d}")
        self.data_file = os.environ.get("DATA_FILE", "")
        self.profile = json.loads(os.environ.get("PROFILE_JSON", "{}"))
        self.max_train = int(os.environ.get("MAX_TRAIN", "800"))
        self.max_eval = int(os.environ.get("MAX_EVAL", "600"))
        self.max_eval_attacks = int(os.environ.get("MAX_EVAL_ATTACKS", "800"))
        self.input_dim = int(os.environ.get("INPUT_DIM", "80"))

        self.splits: dict = {}
        if self.data_file and Path(self.data_file).exists():
            self.splits = _load_one_npz(Path(self.data_file), self.max_train, self.max_eval, self.max_eval_attacks, self.input_dim)
            n_anc = max(32, int(round(0.10 * len(self.splits["train"]))))
            self.splits["anchor"] = self.splits["train"][:n_anc].copy()

        self.ae: Optional[NumPyAutoencoder] = None
        self.tpl: Optional[NumPyAutoencoder] = None
        self.codec: Optional[ErrorFeedbackCodec] = None
        self.reassembly = BoundedReassemblyBuffer(ttl_us=250_000, max_bytes=DEFAULT_REASSEMBLY_CAP_BYTES)
        self.trust = TrustManager()
        self.bandit: Optional[BanditSelector] = None
        self.w_prev_round: Optional[Dict[str, np.ndarray]] = None
        self.w_snapshot_pre_round: Optional[Dict[str, np.ndarray]] = None
        self.last_stats: dict = {"tx_bytes": 0, "rx_bytes": 0, "rounds_trained": 0}

    def init_worker(self, payload: dict) -> dict:
        w0 = _b64_to_np(payload["init_weights"])
        mask_type = str(payload.get("mask_type", "erk_like"))
        target_active = int(payload.get("target_active", 10_000))
        mask_seed = int(payload.get("mask_seed", 900))
        topk_ratio = float(payload.get("topk_ratio", 0.10))
        error_feedback = bool(payload.get("error_feedback", True))
        optimizer = str(payload.get("optimizer", "adam"))
        lr = float(payload.get("lr", 1e-3))
        cap_bytes = int(payload.get("reassembly_cap_bytes", DEFAULT_REASSEMBLY_CAP_BYTES))
        bandit_mode = str(payload.get("bandit_mode", "thompson"))
        k_select = int(payload.get("k_select", 6))
        q_enter = float(payload.get("quarantine_enter", 0.15))
        q_exit = float(payload.get("quarantine_exit", 0.22))
        enable_drift = bool(payload.get("enable_drift_detection", True))
        drift_window = int(payload.get("drift_window", 3))
        drift_delta_thresh = float(payload.get("drift_delta_thresh", 0.25))
        drift_high_trust_min = float(payload.get("drift_high_trust_min", 0.35))
        drift_penalty_mult = float(payload.get("drift_penalty_mult", 1.65))

        mask, mask_meta = make_shared_mask(mask_type, w0, target_active=target_active, mask_seed=mask_seed)
        self.ae = NumPyAutoencoder(input_dim=self.input_dim, optimizer=optimizer, lr=lr)
        self.ae.load_state(w0)
        self.ae.set_mask(mask)
        self.tpl = NumPyAutoencoder(input_dim=self.input_dim, optimizer=optimizer, lr=lr)
        self.tpl.set_mask(mask)
        self.codec = ErrorFeedbackCodec(mask, topk_ratio=topk_ratio, error_feedback=error_feedback, dense_fp32=(mask_type == "dense" and topk_ratio >= 1.0))
        self.reassembly = BoundedReassemblyBuffer(ttl_us=250_000, max_bytes=cap_bytes)
        self.trust = TrustManager(
            quarantine_enter=q_enter,
            quarantine_exit=q_exit,
            enable_drift_detection=enable_drift,
            drift_window=drift_window,
            drift_delta_thresh=drift_delta_thresh,
            drift_high_trust_min=drift_high_trust_min,
            drift_penalty_mult=drift_penalty_mult,
        )
        self.bandit = BanditSelector(self.device_idx, mode=bandit_mode, pool_size=15, k_select=k_select, n_explore=2)
        self.w_prev_round = None
        self.w_snapshot_pre_round = clone_state(self.ae.get_state())
        return {
            "ok": True,
            "device_idx": self.device_idx,
            "device_id": self.device_id,
            "mask_meta": mask_meta,
            "rss_bytes": current_process_rss_bytes(),
        }

    def train_and_publish(self, payload: dict) -> dict:
        assert self.ae is not None and self.codec is not None
        r_idx = int(payload["round_idx"])
        train_seed = int(payload.get("train_seed", 100))
        epochs = int(payload.get("local_epochs", self.profile.get("local_epochs", 2)))
        bs = int(payload.get("batch_size", self.profile.get("batch_size", 32)))
        noisy_std = float(payload.get("noisy_train_std", 0.0))
        loss_clip_c = float(payload.get("loss_clip_c", 0.0))
        use_anchor = bool(payload.get("use_anchor", False))

        self.w_snapshot_pre_round = self.ae.get_state()
        loss = self.ae.train_round(
            self.splits["train"],
            round_idx=r_idx,
            train_seed=train_seed,
            device_idx=self.device_idx,
            local_epochs=epochs,
            batch_size=bs,
            noisy_train_std=noisy_std,
            loss_clip_c=loss_clip_c,
            anchor_x=self.splits.get("anchor") if use_anchor else None,
        )
        blob, cinfo = self.codec.encode_delta(self.ae.get_state(), self.w_snapshot_pre_round)
        self.last_stats["tx_bytes"] += len(blob)
        self.last_stats["rounds_trained"] += 1
        out = {
            "device_idx": self.device_idx,
            "round_idx": r_idx,
            "train_loss": round(loss, 6),
            "codec_info": cinfo,
            "base_b64": _np_to_b64(self.w_snapshot_pre_round),
            "delta_b64": base64.b64encode(blob).decode("ascii"),
            "rss_bytes": current_process_rss_bytes(),
        }
        if bool(payload.get("return_post_state", False)):
            out["post_b64"] = _np_to_b64(self.ae.get_state())
        return out

    def receive_round(self, payload: dict) -> dict:
        assert self.ae is not None and self.tpl is not None and self.codec is not None and self.bandit is not None
        r_idx = int(payload["round_idx"])
        send_us = int(r_idx * 1_000_000)
        dcfg = DefenseConfig(**payload.get("defense_cfg", {}))
        packets = payload.get("packets", [])

        # Select neighbors via bandit over reachable senders
        reachable_srcs = [int(p["src"]) for p in packets]
        chosen = set(self.bandit.select(reachable_srcs, round_idx=r_idx))

        incoming_decoded: List[Tuple[int, Dict[str, np.ndarray]]] = []
        frag_dropped = 0
        for p in packets:
            src = int(p["src"])
            v_src = int(p.get("v_src", src))
            if src not in chosen:
                continue
            raw_blob = base64.b64decode(p["delta_b64"])
            base_st = _b64_to_np(p["base_b64"])
            chunks = fragment_payload(raw_blob, 1200)
            lost_set = {int(i) for i in p.get("lost_frags", [])}
            delays = p.get("frag_delays_us", [15_000] * len(chunks))
            msg_id = f"r{r_idx}_s{v_src}_d{self.device_idx}"
            complete_blob: Optional[bytes] = None
            for fi, ch in enumerate(chunks):
                if fi in lost_set:
                    frag_dropped += 1
                    continue
                self.last_stats["rx_bytes"] += len(ch)
                d_us = send_us + int(delays[fi] if fi < len(delays) else 15_000)
                st_code, blob_out, _ = self.reassembly.push(
                    MessageFragment(msg_id, r_idx, r_idx, v_src, self.device_idx, fi, len(chunks), send_us, d_us, ch, frag_checksum(ch))
                )
                if st_code == "complete" and blob_out is not None:
                    complete_blob = blob_out
            if complete_blob is not None:
                incoming_decoded.append((v_src, self.codec.decode_delta_to_state(complete_blob, base_st)))

        self.reassembly.flush_expired(send_us + 1_000_000)

        w_base = self.ae.get_state()
        trust_map = {s: self.trust.score(s) for s, _ in incoming_decoded}
        accepted, new_w, per_peer, r_sum = aggregate_and_validate_round(
            w_base=w_base,
            w_prev_round=self.w_prev_round,
            incoming_peers=incoming_decoded,
            model_tpl=self.tpl,
            accept_val_x=self.splits["accept_val"],
            cfg=dcfg,
            trust_scores=trust_map,
            quarantined=self.trust.quarantined_peers(),
        )
        for pr in per_peer:
            self.trust.update(pr["src"], pr["evidence"], round_idx=r_idx)
            self.bandit.update_reward(pr["src"], bool(pr["accepted"]), pr["evidence"])
        self.w_prev_round = w_base
        if accepted:
            self.ae.load_state(new_w)

        return {
            "device_idx": self.device_idx,
            "round_idx": r_idx,
            "chosen_peers": sorted(chosen),
            "decoded_count": len(incoming_decoded),
            "frag_dropped": frag_dropped,
            "summary": r_sum,
            "per_peer": [
                {"src": int(pr["src"]), "accepted": bool(pr["accepted"]), "reason": str(pr["reason"])}
                for pr in per_peer
            ],
            "quarantined_peers": sorted(self.trust.quarantined_peers()),
            "peer_trust_scores": self.trust.scores_snapshot(),
            "drift_events": [e for e in self.trust.drift_events if e["round"] == r_idx],
            "peak_reassembly_bytes": int(self.reassembly.peak_bytes),
            "evict_count": int(self.reassembly.evict_count),
            "rss_bytes": current_process_rss_bytes(),
        }

    def evaluate(self, fpr_target: float = 0.01) -> dict:
        assert self.ae is not None
        tr = self.ae.mse_per_sample(self.splits["train"])
        dv = self.ae.mse_per_sample(self.splits["dev"])
        cal = self.ae.mse_per_sample(self.splits["cal"])
        tb = self.ae.mse_per_sample(self.splits["test_benign"])
        ta = self.ae.mse_per_sample(self.splits["test_attack"])
        thr = float(np.percentile(cal, 100.0 * (1.0 - float(fpr_target)))) if len(cal) else float("inf")
        fpr = float((tb > thr).mean()) if len(tb) else 0.0
        tpr = float((ta > thr).mean()) if len(ta) else 0.0
        # Pure NumPy trapezoidal AUROC (no sklearn import needed inside slim container!)
        auroc = 0.0
        if len(tb) and len(ta):
            y = np.concatenate([np.zeros(len(tb), dtype=np.int8), np.ones(len(ta), dtype=np.int8)])
            s = np.concatenate([tb, ta])
            order = np.argsort(-s)
            y_sorted = y[order]
            tp_cum = np.cumsum(y_sorted)
            fp_cum = np.cumsum(1 - y_sorted)
            tpr_c = tp_cum / max(float(y.sum()), 1.0)
            fpr_c = fp_cum / max(float((1 - y).sum()), 1.0)
            auroc = float(np.trapezoid(tpr_c, fpr_c)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_c, fpr_c))
        return {
            "device_idx": self.device_idx,
            "device_id": self.device_id,
            "train_mse": round(float(tr.mean()), 6),
            "dev_mse": round(float(dv.mean()), 6),
            "test_benign_mse": round(float(tb.mean()), 6),
            "fpr": round(fpr, 6),
            "tpr": round(tpr, 6),
            "auroc": round(auroc, 6),
            "peak_reassembly_bytes": int(self.reassembly.peak_bytes),
            "evict_count": int(self.reassembly.evict_count),
            "tx_bytes": int(self.last_stats["tx_bytes"]),
            "rx_bytes": int(self.last_stats["rx_bytes"]),
            "rss_bytes": current_process_rss_bytes(),
            "weight_sha256": state_sha256(self.ae.get_state()),
        }


def make_handler(state: WorkerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return  # quiet HTTP logs

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "device_idx": state.device_idx, "device_id": state.device_id, "rss_bytes": current_process_rss_bytes()})
            elif self.path == "/evaluate":
                self._send_json(200, state.evaluate())
            elif self.path == "/stats":
                self._send_json(200, {**state.last_stats, "peak_reassembly_bytes": state.reassembly.peak_bytes, "rss_bytes": current_process_rss_bytes()})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/init":
                    self._send_json(200, state.init_worker(body))
                elif self.path == "/train_round":
                    self._send_json(200, state.train_and_publish(body))
                elif self.path == "/receive_round":
                    self._send_json(200, state.receive_round(body))
                else:
                    self._send_json(404, {"error": "not_found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    state = WorkerState()
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
