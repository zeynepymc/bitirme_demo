"""Tests for 50-device heterogeneous manifest, docker-compose generation, and AST RNG hygiene."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

from iot50.hetero_data import build_50_device_manifest


def test_manifest_has_exact_50_heterogeneous_devices_across_4_datasets() -> None:
    manifest = build_50_device_manifest()
    assert len(manifest) == 50
    ds_counts = {}
    for m in manifest:
        ds_counts[m["dataset"]] = ds_counts.get(m["dataset"], 0) + 1
    assert ds_counts == {
        "nbaiot10_full": 10,
        "medbiot32_mac": 32,
        "medbiot9": 5,
        "nbaiot30_dirichlet_a01": 3,
    }
    assert len({m["profile"] for m in manifest}) == 4


def test_generate_compose_creates_50_named_services(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent.parent / "scripts" / "generate_compose.py"
    spec = importlib.util.spec_from_file_location("gen_compose", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.generate_compose(tmp_path / "docker-compose.yml")
    text = out.read_text(encoding="utf-8")
    for i in range(50):
        assert f"  iot-dev-{i:02d}:" in text
    assert "  coordinator:" in text
    assert "${FLIOT_DATA_DIR:-/mnt/d/fliot_data/processed}:/data:ro" in text


def test_ast_no_global_rng_or_builtin_hash() -> None:
    pkg_dir = Path(__file__).resolve().parent.parent / "iot50"
    violations = []
    for py in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "random":
                        violations.append(f"{py.name}:{node.lineno} import random")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "hash":
                    violations.append(f"{py.name}:{node.lineno} builtin hash()")
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Attribute)
                    and isinstance(node.func.value.value, ast.Name)
                    and node.func.value.value.id == "np"
                    and node.func.value.attr == "random"
                    and node.func.attr not in ("default_rng", "SeedSequence", "Generator")
                ):
                    violations.append(f"{py.name}:{node.lineno} np.random.{node.func.attr}()")
    assert not violations, f"Hygiene violations: {violations}"
