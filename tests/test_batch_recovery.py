from __future__ import annotations

import json
import stat
from pathlib import Path

from fastedit.batch_execute import run_batch
from fastedit.batch_manifest import load_manifest
from fastedit.batch_plan import create_plan
from fastedit.batch_recovery import cancel_batch, recover_batch


def setup_job(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "root"
    root.mkdir()
    source = root / "x.txt"
    source.write_bytes(b"old")
    source.chmod(0o640)
    manifest = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                              "operations": [{"kind": "literal_replace", "old": "old", "new": "new", "expected_count": 1}]})
    plan = create_plan(manifest, tmp_path / "job")
    return root, plan, source


def test_apply_then_rollback_restores_bytes_and_mode(tmp_path: Path) -> None:
    root, plan, source = setup_job(tmp_path)
    assert run_batch(plan, root)["applied"] == 1
    assert stat.S_IMODE(source.stat().st_mode) == 0o640  # apply preserves planned mode
    assert recover_batch(plan.parent, root)["rolled_back"] == 1
    assert source.read_bytes() == b"old"
    assert stat.S_IMODE(source.stat().st_mode) == 0o640


def test_external_modification_is_untouched(tmp_path: Path) -> None:
    root, plan, source = setup_job(tmp_path)
    run_batch(plan, root)
    source.write_bytes(b"external")
    assert recover_batch(plan.parent, root)["refused"] == 1
    assert source.read_bytes() == b"external"


def test_missing_mode_metadata_refuses_rollback(tmp_path: Path) -> None:
    root, plan, source = setup_job(tmp_path)
    run_batch(plan, root)
    journal = plan.parent / "journal.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    for event in events:
        event.pop("mode", None)
    journal.write_text("".join(json.dumps(event) + "\n" for event in events))
    assert recover_batch(plan.parent, root)["refused"] == 1
    assert source.read_bytes() == b"new"


def test_repeated_rollback_is_idempotent(tmp_path: Path) -> None:
    root, plan, source = setup_job(tmp_path)
    run_batch(plan, root)
    assert recover_batch(plan.parent, root)["rolled_back"] == 1
    assert recover_batch(plan.parent, root)["rolled_back"] == 1
    assert source.read_bytes() == b"old"


def test_cancel_before_run_writes_nothing(tmp_path: Path) -> None:
    root, plan, source = setup_job(tmp_path)
    cancel_batch(plan.parent)
    assert run_batch(plan, root)["cancelled"] == 1
    assert source.read_bytes() == b"old"
    assert not (plan.parent / "originals").exists()


def test_corrupt_backup_fails_recovery(tmp_path: Path) -> None:
    root, plan, source = setup_job(tmp_path)
    run_batch(plan, root)
    backup = next((plan.parent / "originals").glob("*.bak"))
    backup.write_bytes(b"corrupt")
    assert recover_batch(plan.parent, root)["failed"] == 1
    assert source.read_bytes() == b"new"
