"""Hermetic batch append/prepend across many files (TRDD-2DHO00TW).

This replaced a real-model stress test that measured the model echo step: batch
append/prepend no longer call a model, so the lifecycle runs in the default tier.
"""

from __future__ import annotations

import hashlib

import pytest

from fastedit.batch_execute import run_batch
from fastedit.batch_manifest import load_manifest
from fastedit.batch_plan import create_plan, read_plan
from fastedit.batch_recovery import recover_batch


@pytest.mark.parametrize("kind", ["append", "prepend"])
def test_hermetic_batch_boundary_lifecycle(tmp_path, kind, monkeypatch):
    """Plan, apply, resume and roll back an append/prepend over 200 files with no model."""
    for key in ("FASTEDIT_BACKUP_DIR", "FASTEDIT_LOCK_DIR", "FASTEDIT_HUB_DIR"):
        directory = tmp_path / key.lower()
        directory.mkdir()
        monkeypatch.setenv(key, str(directory))
    root = tmp_path / "source"
    root.mkdir()
    originals: dict[str, bytes] = {}
    for index in range(200):
        name = f"record-{index:04}.txt"
        originals[name] = f"record {index}\n".encode()
        (root / name).write_bytes(originals[name])
    job = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                         "operations": [{"kind": kind, "content": "batch status"}]})
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in originals.items()}
    plan = create_plan(job, tmp_path / f"job-{kind}")
    assert {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in root.iterdir()} == hashes
    entries = list(read_plan(plan, root))
    refused = [entry for entry in entries if entry["status"] != "planned"]
    assert not refused, f"hermetic boundary planning refused files: {refused[:20]}"
    assert len(entries) == 200
    run_batch(plan, root)
    for name, original in originals.items():
        expected = (original + b"batch status\n") if kind == "append" else (b"batch status\n" + original)
        assert (root / name).read_bytes() == expected, f"wrong bytes for {name}"
    assert run_batch(plan, root, resume=True)["unchanged"] == 200
    assert recover_batch(plan.parent, root)["rolled_back"] == 200
    for name, original in originals.items():
        assert (root / name).read_bytes() == original, f"rollback mismatch for {name}"
