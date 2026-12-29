"""Fragmentation and hard-capped 90 KiB (92,160 B) BoundedReassemblyBuffer (SRS-KAY-07b, SRS-GUV-02)."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

DEFAULT_REASSEMBLY_CAP_BYTES = 92_160  # 90 KiB exact hard cap


@dataclass(frozen=True)
class MessageFragment:
    msg_id: str
    seq_no: int
    round_idx: int
    src: int
    dst: int
    frag_idx: int
    total_frags: int
    send_us: int
    deliver_us: int
    payload: bytes
    checksum: str


def fragment_payload(blob: bytes, frag_payload_bytes: int = 1200) -> List[bytes]:
    cap = int(frag_payload_bytes)
    n_frags = max(1, int(math.ceil(len(blob) / cap)))
    return [blob[i * cap : (i + 1) * cap] for i in range(n_frags)]


def frag_checksum(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class BoundedReassemblyBuffer:
    """Receiver-side fragment reassembly buffer enforcing TTL, dedup, AND hard byte cap."""

    def __init__(self, ttl_us: int = 250_000, max_bytes: int = DEFAULT_REASSEMBLY_CAP_BYTES):
        self.ttl_us = int(ttl_us)
        self.max_bytes = int(max_bytes)
        self._pending: Dict[str, dict] = {}
        self._order: List[str] = []  # insertion order for deterministic oldest-first eviction
        self._completed_msgs: set[str] = set()
        self._seen_seq: Dict[Tuple[int, int], str] = {}
        self.current_bytes: int = 0
        self.peak_bytes: int = 0
        self.evict_count: int = 0
        self.full_drop_count: int = 0

    def _update_peak(self) -> None:
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes

    def _drop_pending(self, msg_id: str) -> None:
        entry = self._pending.pop(msg_id, None)
        if entry is not None:
            self.current_bytes -= entry["bytes"]
        if msg_id in self._order:
            self._order.remove(msg_id)

    def _evict_oldest_except(self, keep_msg_id: str) -> Optional[str]:
        for mid in list(self._order):
            if mid != keep_msg_id and mid in self._pending:
                self._drop_pending(mid)
                self.evict_count += 1
                return mid
        return None

    def push(self, frag: MessageFragment) -> Tuple[str, Optional[bytes], dict]:
        meta = {
            "msg_id": frag.msg_id,
            "seq_no": frag.seq_no,
            "round": frag.round_idx,
            "src": frag.src,
            "dst": frag.dst,
            "frag_idx": frag.frag_idx,
            "send_us": frag.send_us,
            "deliver_us": frag.deliver_us,
        }

        if (
            not frag.msg_id
            or frag.total_frags <= 0
            or frag.frag_idx < 0
            or frag.frag_idx >= frag.total_frags
            or frag_checksum(frag.payload) != frag.checksum
        ):
            return "bad_checksum_or_len", None, meta

        seq_key = (frag.src, frag.seq_no)
        prev_msg_id = self._seen_seq.get(seq_key)
        if prev_msg_id is not None and prev_msg_id != frag.msg_id:
            return "duplicate_seq", None, meta
        self._seen_seq[seq_key] = frag.msg_id

        if frag.msg_id in self._completed_msgs:
            return "already_completed", None, meta

        if (frag.deliver_us - frag.send_us) > self.ttl_us:
            self._drop_pending(frag.msg_id)
            return "ttl_expired", None, meta

        entry = self._pending.get(frag.msg_id)
        if entry is not None and frag.frag_idx in entry["frags"]:
            return "duplicate_frag", None, meta

        frag_len = len(frag.payload)
        if self.max_bytes > 0 and frag_len > self.max_bytes:
            self.full_drop_count += 1
            return "buffer_full_drop", None, meta

        evicted_ids: List[str] = []
        if self.max_bytes > 0:
            while (self.current_bytes + frag_len) > self.max_bytes:
                ev = self._evict_oldest_except(frag.msg_id)
                if ev is None:
                    self.full_drop_count += 1
                    return "buffer_full_drop", None, {**meta, "evicted": evicted_ids}
                evicted_ids.append(ev)

        if entry is None:
            entry = {
                "src": frag.src,
                "dst": frag.dst,
                "seq_no": frag.seq_no,
                "round": frag.round_idx,
                "send_us": frag.send_us,
                "total_frags": frag.total_frags,
                "frags": {},
                "bytes": 0,
            }
            self._pending[frag.msg_id] = entry
            self._order.append(frag.msg_id)

        entry["frags"][frag.frag_idx] = frag.payload
        entry["bytes"] += frag_len
        self.current_bytes += frag_len
        self._update_peak()

        if len(entry["frags"]) == entry["total_frags"]:
            ordered = [entry["frags"][i] for i in range(entry["total_frags"])]
            blob = b"".join(ordered)
            self._drop_pending(frag.msg_id)
            self._completed_msgs.add(frag.msg_id)
            extra = {"reassembled_bytes": len(blob)}
            if evicted_ids:
                extra["evicted"] = evicted_ids
            return "complete", blob, {**meta, **extra}

        if evicted_ids:
            return "buffer_evict", None, {**meta, "evicted": evicted_ids}
        return "accepted_frag", None, meta

    def flush_expired(self, now_us: int) -> List[dict]:
        expired: List[dict] = []
        for msg_id in sorted(list(self._pending.keys())):
            entry = self._pending[msg_id]
            if (int(now_us) - entry["send_us"]) >= self.ttl_us:
                expired.append({
                    "event": "incomplete_timeout",
                    "msg_id": msg_id,
                    "seq_no": entry["seq_no"],
                    "round": entry["round"],
                    "src": entry["src"],
                    "dst": entry["dst"],
                    "received_frags": len(entry["frags"]),
                    "total_frags": entry["total_frags"],
                    "now_us": int(now_us),
                })
                self._drop_pending(msg_id)
        return expired
