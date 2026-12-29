"""50 heterogeneous virtual IoT devices built read-only from 4 distinct 80-feature datasets.

Fleet composition (50 total devices, 3 botnet families: Gafgyt, Mirai, Torii):
- dev_00..dev_09 (10): nbaiot10_full        (10 physical commercial IoT devices)
- dev_10..dev_41 (32): medbiot32_mac        (32 MAC-level emulated fan/light/lock/switch devices)
- dev_42..dev_46  (5): medbiot9             (5 Torii botnet devices)
- dev_47..dev_49  (3): nbaiot30_dirichlet_a01 (3 extreme non-IID Dirichlet alpha=0.1 devices)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .rng_streams import ATTACK, DATA, rng

DATA_ROOT = Path(os.environ.get("FLIOT_DATA_DIR", r"D:\fliot_data\processed" if os.name == "nt" else "/data"))

PROFILES = [
    {"profile": "mcu_constrained", "p_wake": 0.55, "local_epochs": 1, "batch_size": 32, "mem_limit_kb": 512},
    {"profile": "sensor_sleepy", "p_wake": 0.50, "local_epochs": 2, "batch_size": 32, "mem_limit_kb": 512},
    {"profile": "edge_camera", "p_wake": 0.75, "local_epochs": 2, "batch_size": 32, "mem_limit_kb": 512},
    {"profile": "smart_hub", "p_wake": 0.85, "local_epochs": 2, "batch_size": 32, "mem_limit_kb": 512},
]


def _cap_prefix(arr: np.ndarray, cap: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    return a[: int(cap)].copy() if len(a) > int(cap) else a.copy()


def _cap_linspace(arr: np.ndarray, cap: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if len(a) <= int(cap):
        return a.copy()
    idx = np.linspace(0, len(a) - 1, int(cap), dtype=np.int64)
    return a[idx].copy()


def _load_one_npz(npz_path: Path, max_train: int, max_eval: int, max_eval_attacks: int, input_dim: int) -> dict:
    z = np.load(npz_path)
    atk_keys = sorted([k for k in z.files if k.startswith("atk_")])
    atk_parts = [np.asarray(z[k], dtype=np.float32) for k in atk_keys if len(z[k]) > 0]
    if atk_parts:
        atk_all = _cap_linspace(np.concatenate(atk_parts, axis=0), max_eval_attacks)
    else:
        atk_all = np.empty((0, input_dim), dtype=np.float32)
    pp = np.asarray(z["poison_pool"], dtype=np.float32) if "poison_pool" in z.files else np.empty((0, input_dim), dtype=np.float32)
    out = {
        "train": _cap_prefix(z["train"], max_train),
        "dev": _cap_prefix(z["dev"], max_eval),
        "accept_val": _cap_prefix(z["accept_val"], max_eval),
        "cal": _cap_prefix(z["cal"], max_eval),
        "test_benign": _cap_prefix(z["test_benign"], max_eval),
        "test_attack": atk_all,
        "poison_pool": _cap_prefix(pp, 1000) if len(pp) > 0 else pp,
    }
    z.close()
    return out


def build_50_device_manifest(data_root: Optional[Union[str, Path]] = None) -> List[dict]:
    """Return deterministic manifest of exactly 50 heterogeneous virtual devices."""
    root = Path(data_root) if data_root is not None else DATA_ROOT
    specs: List[Tuple[str, str, str]] = []  # (dataset_name, source_device_id, family_tag)

    nb_meta = json.loads((root / "nbaiot10_full" / "meta.json").read_text(encoding="utf-8"))
    for d in sorted(nb_meta["device_ids"]):
        specs.append(("nbaiot10_full", d, "gafgyt+mirai" if d not in ("Ennio_Doorbell", "Samsung_SNH_1011_N_Webcam") else "gafgyt"))

    mb32_meta = json.loads((root / "medbiot32_mac" / "meta.json").read_text(encoding="utf-8"))
    for d in sorted(mb32_meta["device_ids"]):
        specs.append(("medbiot32_mac", d, "medbiot_mirai"))

    for d in ("torii_fan", "torii_light", "torii_lock", "torii_raspberry2", "torii_switch"):
        specs.append(("medbiot9", d, "medbiot_torii"))

    for d in ("dev_00", "dev_01", "dev_02"):
        specs.append(("nbaiot30_dirichlet_a01", d, "dirichlet_a01"))

    assert len(specs) == 50, f"Expected 50 devices, got {len(specs)}"

    manifest: List[dict] = []
    for idx, (ds, src_id, fam_tag) in enumerate(specs):
        prof = PROFILES[idx % len(PROFILES)]
        npz_path = root / ds / f"{src_id}.npz"
        manifest.append({
            "device_idx": idx,
            "device_id": f"iot_{idx:02d}_{ds[:4]}_{src_id[:16]}",
            "dataset": ds,
            "source_device_id": src_id,
            "attack_family_tag": fam_tag,
            "npz_path": str(npz_path),
            "container_name": f"iot-dev-{idx:02d}",
            "container_port": 8000,
            "local_port": 19000 + idx,
            **prof,
        })
    return manifest


def load_50_heterogeneous_fleet(
    data_root: Union[str, Path] = DATA_ROOT,
    max_train: int = 800,
    max_eval: int = 600,
    max_eval_attacks: int = 800,
    input_dim: int = 80,
) -> Tuple[List[dict], Dict[str, dict]]:
    """Load all 50 heterogeneous virtual devices strictly read-only."""
    manifest = build_50_device_manifest(data_root)
    bundle: Dict[str, dict] = {}
    for entry in manifest:
        p = Path(entry["npz_path"])
        if not p.exists():
            raise FileNotFoundError(f"Missing preprocessed device file: {p}")
        sp = _load_one_npz(p, max_train=max_train, max_eval=max_eval, max_eval_attacks=max_eval_attacks, input_dim=input_dim)
        # Deployment-fixed clean anchor set (10% prefix of clean train, never poisoned)
        n_anc = max(32, int(round(0.10 * len(sp["train"]))))
        sp["anchor"] = sp["train"][:n_anc].copy()
        bundle[entry["device_id"]] = sp
    return manifest, bundle


def inject_dirty_training_rows(
    X_train: np.ndarray,
    poison_pool: np.ndarray,
    dirty_frac: float,
    attack_seed: int,
    device_idx: int,
) -> np.ndarray:
    """Replace `dirty_frac` fraction of local training rows with disjoint attack rows (SRS-SAV-07)."""
    df = float(dirty_frac)
    if df <= 0.0 or poison_pool.shape[0] == 0:
        return np.asarray(X_train, dtype=np.float32)
    g = rng(attack_seed, ATTACK, device_idx, 77, int(round(df * 1000)))
    n_total = len(X_train)
    n_dirty = max(1, int(round(n_total * df)))
    n_keep = max(1, n_total - n_dirty)
    keep_idx = g.choice(n_total, size=n_keep, replace=False)
    p_idx = g.choice(len(poison_pool), size=n_dirty, replace=(n_dirty > len(poison_pool)))
    mixed = np.vstack([X_train[keep_idx], poison_pool[p_idx]]).astype(np.float32)
    g.shuffle(mixed)
    return mixed


def make_synthetic_fleet(
    n_devices: int = 10,
    data_seed: int = 101,
    input_dim: int = 80,
    n_train: int = 160,
    n_eval: int = 80,
) -> Tuple[List[dict], Dict[str, dict]]:
    """Deterministic heterogeneous synthetic fleet for fast unit tests."""
    manifest: List[dict] = []
    bundle: Dict[str, dict] = {}
    for i in range(n_devices):
        g = rng(data_seed, DATA, i, input_dim, 0)
        center = g.normal(0.0, 0.85, size=(1, input_dim)).astype(np.float32)
        scale = float(0.35 + 0.12 * (i % 4))
        dev_id = f"syn_{i:02d}"
        prof = PROFILES[i % len(PROFILES)]
        tr = (center + g.normal(0.0, scale, (n_train, input_dim))).astype(np.float32)
        atk = (center + 2.7 + g.normal(0.0, scale, (n_eval, input_dim))).astype(np.float32)
        manifest.append({
            "device_idx": i,
            "device_id": dev_id,
            "dataset": f"syn_ds_{i % 4}",
            "source_device_id": dev_id,
            "attack_family_tag": "synthetic",
            "npz_path": "in_memory",
            "container_name": f"iot-dev-{i:02d}",
            "container_port": 8000,
            "local_port": 19000 + i,
            **prof,
        })
        bundle[dev_id] = {
            "train": tr,
            "anchor": tr[: max(16, n_train // 10)].copy(),
            "dev": (center + g.normal(0.0, scale, (n_eval, input_dim))).astype(np.float32),
            "accept_val": (center + g.normal(0.0, scale, (n_eval, input_dim))).astype(np.float32),
            "cal": (center + g.normal(0.0, scale, (n_eval, input_dim))).astype(np.float32),
            "test_benign": (center + g.normal(0.0, scale, (n_eval, input_dim))).astype(np.float32),
            "test_attack": atk,
            "poison_pool": atk.copy(),
        }
    return manifest, bundle
