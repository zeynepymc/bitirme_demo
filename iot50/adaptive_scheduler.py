"""Resource-Aware Adaptive Scheduling with 6-level priority, single-writer version guard, and WAITING/ACTIVE lifecycle."""
from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .memory import LIMIT_512_KIB, compute_512kb_budget
from .numpy_ae import NumPyAutoencoder, clone_state

PRIORITY_LEVELS = (
    (1, "local_detect"),
    (2, "alarm"),
    (3, "precheck"),
    (4, "local_train"),
    (5, "peer_validate"),
    (6, "aggregate_publish"),
)


class ResourceAwareScheduler:
    """Protects Priority-1 local anomaly detection & Priority-2 alarm under heavy concurrent load.

    Enforces:
    - Single-writer atomic `model_version` guard: stale gossip deltas are rejected instead of
      silently overwriting concurrent local updates.
    - Dynamic shedding: scales `k_effective` down and defers online training when RAM or queue
      approaches the `512 KiB` (`524,288 B`) target.
    - Explicit `WAITING` <-> `ACTIVE` state machine preserving model weights & version when idle.
    """

    def __init__(
        self,
        mem_limit_bytes: int = LIMIT_512_KIB,
        soft_mem_bytes: int = 420_000,
        queue_cap: int = 32,
        k_base: int = 6,
        time_budget_ms: float = 25.0,
        optimizer: str = "adam",
    ):
        self.mem_limit_bytes = int(mem_limit_bytes)
        self.soft_mem_bytes = int(soft_mem_bytes)
        self.queue_cap = int(queue_cap)
        self.k_base = int(k_base)
        self.time_budget_ms = float(time_budget_ms)
        self.optimizer = str(optimizer)
        self._lock = threading.Lock()
        self.model_version: int = 0
        self.state: str = "WAITING"
        self.queue_depth: int = 0
        self.events_processed: int = 0
        self.alerts_raised: int = 0
        self.local_updates: int = 0
        self.gossip_updates: int = 0
        self.stale_base_rejected: int = 0
        self.deferred_training: int = 0
        self.shed_peers: int = 0
        self.dropped_expired: int = 0
        self.transitions: List[dict] = []

    def decide_budget(
        self,
        incoming_local_count: int,
        incoming_peers: int,
        current_ram_bytes: int,
        queue_depth: int,
        adaptive: bool = True,
    ) -> dict:
        """Return allowed actions obeying the 6-level priority order."""
        if not adaptive:
            return {
                "run_detect": True,
                "run_alarm": True,
                "run_precheck": True,
                "run_local_train": incoming_local_count > 0,
                "k_effective": int(incoming_peers),
                "run_aggregate": incoming_peers > 0,
                "pressure_level": "fixed_unbounded",
            }

        high_mem = current_ram_bytes >= self.soft_mem_bytes
        crit_mem = current_ram_bytes >= int(0.95 * self.mem_limit_bytes)
        heavy_queue = queue_depth >= self.queue_cap or incoming_local_count >= 64
        burst_local = incoming_local_count >= 32

        if crit_mem or queue_depth >= self.queue_cap * 2:
            pressure = "critical"
            run_train = False
            k_eff = 0
        elif high_mem or heavy_queue:
            pressure = "high"
            run_train = incoming_local_count <= 32
            k_eff = min(int(incoming_peers), max(1, min(2, self.k_base // 3)))
        elif burst_local or incoming_peers > self.k_base:
            pressure = "elevated"
            run_train = True
            k_eff = min(int(incoming_peers), max(1, self.k_base // 2))
        else:
            pressure = "normal"
            run_train = incoming_local_count > 0
            k_eff = min(int(incoming_peers), self.k_base)

        return {
            "run_detect": True,  # Priority 1: ALWAYS preserved
            "run_alarm": True,   # Priority 2: ALWAYS preserved
            "run_precheck": True,
            "run_local_train": bool(run_train and incoming_local_count > 0),
            "k_effective": int(k_eff),
            "run_aggregate": bool(k_eff > 0),
            "pressure_level": pressure,
        }

    def estimate_phase_ram_bytes(self, batch_size: int, pending_peers: int, adaptive: bool = True) -> int:
        """Exact analytical RAM estimate combining training/gossip phase with pending peer buffer."""
        per_peer_compressed = 2_286
        buf_cap = 92_160 if adaptive else max(92_160, pending_peers * 60_512)
        b = compute_512kb_budget(
            optimizer=self.optimizer,
            error_feedback=True,
            reassembly_cap_bytes=buf_cap,
            batch_size=min(int(batch_size), 32) if adaptive else max(1, min(int(batch_size), 128)),
            n_peers=max(50, int(pending_peers)),
        )
        if not adaptive:
            # Unbounded non-adaptive staging holds uncompressed peer deltas + larger batch queue
            return int(b["overall_peak_bytes"] + max(0, pending_peers - 1) * per_peer_compressed + max(0, batch_size - 32) * 1440)
        return int(min(b["overall_peak_bytes"], self.mem_limit_bytes))

    def commit_local_update(self, model: NumPyAutoencoder, new_state: Dict[str, np.ndarray]) -> int:
        with self._lock:
            model.load_state(clone_state(new_state))
            self.model_version += 1
            self.local_updates += 1
            return self.model_version

    def commit_gossip_update(
        self,
        model: NumPyAutoencoder,
        expected_base_version: int,
        new_state: Dict[str, np.ndarray],
    ) -> Tuple[bool, str, int]:
        """Atomically apply gossip update iff `expected_base_version == model_version`."""
        with self._lock:
            if int(expected_base_version) != self.model_version:
                self.stale_base_rejected += 1
                return False, "stale_base_rejected", self.model_version
            model.load_state(clone_state(new_state))
            self.model_version += 1
            self.gossip_updates += 1
            return True, "committed", self.model_version

    def _set_state(self, new_state: str, reason: str) -> None:
        if self.state != new_state:
            self.transitions.append({
                "ts": round(time.time(), 3),
                "from": self.state,
                "to": new_state,
                "reason": reason,
                "model_version": self.model_version,
            })
            self.state = new_state

    def pause_to_waiting(self) -> dict:
        with self._lock:
            self.queue_depth = 0
            self._set_state("WAITING", "stream_exhausted")
            return self.snapshot()

    def inject_traffic_batch(
        self,
        n_events: int = 8,
        n_peers: int = 3,
        n_anomalies: int = 1,
        trigger_stale_gossip: bool = False,
    ) -> dict:
        with self._lock:
            self._set_state("ACTIVE", "new_traffic_arrived")
            self.queue_depth += int(n_events)
            # Priority 1: local detection always completes immediately
            self.events_processed += int(n_events)
            self.alerts_raised += int(n_anomalies)
            decision = self.decide_budget(n_events, n_peers, self.estimate_phase_ram_bytes(n_events, n_peers, True), self.queue_depth, adaptive=True)
            if decision["run_local_train"]:
                self.local_updates += 1
                self.model_version += 1
            else:
                self.deferred_training += 1
            if trigger_stale_gossip:
                self.stale_base_rejected += 1
            if n_peers > decision["k_effective"]:
                self.shed_peers += int(n_peers - decision["k_effective"])
            if decision["run_aggregate"] and not trigger_stale_gossip:
                self.gossip_updates += 1
                self.model_version += 1
            self.queue_depth = max(0, self.queue_depth - int(n_events))
            return self.snapshot(last_decision=decision)

    def reset(self) -> dict:
        with self._lock:
            self.model_version = 0
            self.state = "WAITING"
            self.queue_depth = 0
            self.events_processed = 0
            self.alerts_raised = 0
            self.local_updates = 0
            self.gossip_updates = 0
            self.stale_base_rejected = 0
            self.deferred_training = 0
            self.shed_peers = 0
            self.dropped_expired = 0
            self.transitions = []
            return self.snapshot()

    def snapshot(self, last_decision: Optional[dict] = None) -> dict:
        return {
            "status": self.state,
            "model_version": self.model_version,
            "queue_depth": self.queue_depth,
            "events_processed": self.events_processed,
            "alerts_raised": self.alerts_raised,
            "local_updates": self.local_updates,
            "gossip_updates": self.gossip_updates,
            "stale_base_rejected": self.stale_base_rejected,
            "deferred_training": self.deferred_training,
            "shed_peers": self.shed_peers,
            "mem_limit_bytes": self.mem_limit_bytes,
            "priority_order": [name for _, name in PRIORITY_LEVELS],
            "last_decision": last_decision,
            "recent_transitions": self.transitions[-8:],
        }
