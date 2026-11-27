from __future__ import annotations

import hashlib
import json
import os
import time

import pytest

from fastedit.batch_execute import run_batch
from fastedit.batch_manifest import load_manifest
from fastedit.batch_plan import create_plan, read_plan
from fastedit.batch_recovery import recover_batch


@pytest.mark.llm
@pytest.mark.stress
@pytest.mark.parametrize("kind", ["append", "prepend"])
def test_real_model_thousand_file_batch_boundary_lifecycle(tmp_path, tmp_path_factory, kind, monkeypatch):
    if os.environ.get("FASTEDIT_RUN_STRESS") != "1":
        pytest.skip("set FASTEDIT_RUN_STRESS=1 to run the real-model thousand-file stress test")
    pytest.importorskip("mlx")
    from llm_fixtures import resolve_real_model_path

    from fastedit.batch_boundary import make_boundary_generator

    model_path = resolve_real_model_path()
    root = tmp_path / "source"
    root.mkdir()
    originals: dict[str, bytes] = {}
    for index in range(500):
        name = f"record-{index:04}.txt"
        originals[name] = f"record {index}\n".encode()
        (root / name).write_bytes(originals[name])
    job = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                         "operations": [{"kind": kind, "content": "batch status"}]})
    cache_dir = tmp_path_factory.mktemp("batch-boundary-model-cache")
    env_dirs = {key: tmp_path / name for key, name in (
        ("FASTEDIT_BACKUP_DIR", "backups"), ("FASTEDIT_LOCK_DIR", "locks"),
        ("FASTEDIT_HUB_DIR", "hub"))}
    for path in env_dirs.values():
        path.mkdir()
        monkeypatch.setenv(next(key for key, value in env_dirs.items() if value == path), str(path))
    generator = make_boundary_generator({"model_path": model_path, "cache_dir": str(cache_dir),
                                         "timeout_s": 30, "max_model_calls": 1500})
    deadline = time.monotonic() + 45 * 60
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in originals.items()}
    plan = create_plan(job, tmp_path / f"job-{kind}", boundary_generator=generator)
    assert time.monotonic() < deadline, "planning exceeded the 45-minute global deadline"
    assert {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in root.iterdir()} == hashes
    entries = list(read_plan(plan, root))
    refused = [entry for entry in entries if entry["status"] != "planned"]
    assert not refused, f"real-model boundary generation refused files: {refused[:20]}"
    assert len(entries) == 500
    # ubs:ignore -- a decode error must fail the test, not be caught
    budget = json.loads((plan.parent / "model-budget.json").read_text())
    assert budget["used"] >= 500, f"real model worker calls={budget['used']}"

    def within_deadline(result):
        assert time.monotonic() < deadline, "batch lifecycle exceeded the 45-minute global deadline"
        return result

    within_deadline(run_batch(plan, root))
    for name, original in originals.items():
        expected = (original + b"batch status\n") if kind == "append" else (b"batch status\n" + original)
        assert (root / name).read_bytes() == expected, f"wrong bytes for {name}"
    within_deadline(run_batch(plan, root, resume=True))
    assert run_batch(plan, root, resume=True)["unchanged"] == 500
    assert within_deadline(recover_batch(plan.parent, root))["rolled_back"] == 500
    for name, original in originals.items():
        assert (root / name).read_bytes() == original, f"rollback mismatch for {name}"
