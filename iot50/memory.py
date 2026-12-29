"""Phase-by-phase 512 KiB (524,288 B) memory accounting + physical OS RSS / tracemalloc probes (SRS-KAY-01)."""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import math
import os
import sys
import tracemalloc
from typing import Dict

LIMIT_512_KIB = 524_288


def compute_512kb_budget(
    param_count: int = 15_128,
    active_params: int = 10_000,
    optimizer: str = "adam",
    error_feedback: bool = True,
    reassembly_cap_bytes: int = 92_160,
    batch_size: int = 32,
    n_peers: int = 50,
    hidden_sum: int = 280,  # 64+32+8+32+64+80
    input_dim: int = 80,
    clf_head_params: int = 321,
) -> dict:
    """Compute exact analytical phase-by-phase RAM budget against 512 KiB (524,288 B)."""
    opt = str(optimizer).lower()
    model_bytes = int(param_count) * 4
    clf_bytes = int(clf_head_params) * 4
    mask_bitmap_bytes = int(math.ceil(param_count / 8.0))
    ef_residual_bytes = int(active_params) * 4 if error_feedback else 0

    if opt == "adam":
        opt_bytes = int(param_count) * 8  # m + v in FP32
    elif opt in ("sgd_momentum", "sgd_m"):
        opt_bytes = int(param_count) * 4  # momentum buffer in FP32
    elif opt == "sgd":
        opt_bytes = 0
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    grad_bytes = int(param_count) * 4
    # Forward + backward activations for one mini-batch of size B
    act_bytes = int(batch_size) * (int(input_dim) + int(hidden_sum)) * 4
    # Combined validation temporary model + running peer average (in-place uses 1 copy, safe 2 copies)
    comb_temp_in_place = model_bytes
    comb_temp_two_buf = 2 * model_bytes
    # Compact trust + bandit + alarm metadata tables (~48 B per peer)
    metadata_bytes = int(n_peers) * 48 + 4096  # +4 KB stack/alarm ring

    # Two distinct non-overlapping phases:
    # Phase A: Local Training Peak
    train_items = {
        "ae_weights_fp32": model_bytes,
        "clf_head_fp32": clf_bytes,
        "shared_mask_bitmap": mask_bitmap_bytes,
        "error_feedback_residual_fp32": ef_residual_bytes,
        "optimizer_state_fp32": opt_bytes,
        "gradients_fp32": grad_bytes,
        "batch_activations_fp32": act_bytes,
        "trust_bandit_alarm_tables": metadata_bytes,
    }
    # Phase B: Gossip Receive / Validate Peak (gradients & activations freed)
    gossip_items = {
        "ae_weights_fp32": model_bytes,
        "clf_head_fp32": clf_bytes,
        "shared_mask_bitmap": mask_bitmap_bytes,
        "error_feedback_residual_fp32": ef_residual_bytes,
        "optimizer_state_fp32": opt_bytes,
        "bounded_reassembly_buffer": int(reassembly_cap_bytes),
        "combined_candidate_temp_in_place": comb_temp_in_place,
        "trust_bandit_alarm_tables": metadata_bytes,
    }
    train_peak = sum(train_items.values())
    gossip_peak = sum(gossip_items.values())
    overall_peak = max(train_peak, gossip_peak)

    return {
        "optimizer": opt,
        "error_feedback": bool(error_feedback),
        "limit_bytes": LIMIT_512_KIB,
        "train_phase_bytes": int(train_peak),
        "gossip_phase_bytes": int(gossip_peak),
        "overall_peak_bytes": int(overall_peak),
        "within_512kib": bool(overall_peak <= LIMIT_512_KIB),
        "headroom_bytes": int(LIMIT_512_KIB - overall_peak),
        "utilization_pct": round(100.0 * overall_peak / LIMIT_512_KIB, 2),
        "train_breakdown": train_items,
        "gossip_breakdown": gossip_items,
        "note": "Combined temp uses 1x model buffer (in-place accumulator); 2x copy adds +60,512 B.",
        "gossip_two_buf_bytes": int(gossip_peak + (comb_temp_two_buf - comb_temp_in_place)),
    }


def current_process_rss_bytes(pid: int | None = None) -> int:
    """Measure real OS WorkingSet / RSS bytes of `pid` (current process if None)."""
    target_pid = os.getpid() if pid is None else int(pid)
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        PROCESS_VM_READ = 0x0010
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, target_pid)
        if not handle:
            return 0
        try:
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
            return int(pmc.WorkingSetSize) if ok else 0
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    # POSIX fallback
    try:
        with open(f"/proc/{target_pid}/statm", "r", encoding="utf-8") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return 0


def measure_tracemalloc_peak(fn) -> tuple[object, int]:
    """Run `fn()` under Python `tracemalloc` and return `(result, peak_py_bytes)`."""
    tracemalloc.start()
    try:
        res = fn()
        _, peak = tracemalloc.get_traced_memory()
        return res, int(peak)
    finally:
        tracemalloc.stop()
