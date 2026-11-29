from __future__ import annotations

from pathlib import Path

import pytest

from fastedit.batch_execute import run_batch
from fastedit.batch_manifest import load_manifest
from fastedit.batch_plan import create_plan


def plan(tmp_path: Path, content: str = "new") -> tuple[Path, Path]:
    root = tmp_path / "root"
    root.mkdir()
    (root / "x.txt").write_text("old")
    job = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                         "operations": [{"kind": "literal_replace", "old": "old", "new": content, "expected_count": 1}]})
    directory = tmp_path / "job"
    result = create_plan(job, directory)
    return root, result


def test_apply_resumes_cancelled_job(tmp_path):
    root, path = plan(tmp_path)
    (path.parent / "cancel").write_text("cancel")
    assert not (path.parent / "journal.jsonl").exists()
    assert run_batch(path, root, resume=True)["applied"] == 1
    assert not (path.parent / "cancel").exists()
    assert (root / "x.txt").read_text() == "new"


def test_apply_idempotent(tmp_path):
    root, path = plan(tmp_path)
    assert run_batch(path, root)["applied"] == 1
    assert run_batch(path, root, resume=True)["unchanged"] == 1


def test_interrupt_after_replace_reconciles(tmp_path):
    root, path = plan(tmp_path)
    def stop(_): raise RuntimeError("simulated interruption")
    assert run_batch(path, root, after_replace=stop)["failed"] == 1
    result = run_batch(path, root, resume=True)
    assert result["applied"] == 1
    assert (root / "x.txt").read_text() == "new"


def test_same_size_path_swap_before_replace_is_refused(tmp_path):
    root, path = plan(tmp_path)
    source = root / "x.txt"
    external = root / "external.txt"
    original_external = b"evil"

    def swap(_):
        external.write_bytes(original_external)
        source.unlink()
        source.symlink_to(external)

    result = run_batch(path, root, before_replace=swap)

    assert result["failed"] == 1
    assert external.read_bytes() == original_external
    assert source.is_symlink()


def test_external_edit_refused(tmp_path):
    root, path = plan(tmp_path)
    (root / "x.txt").write_text("outside")
    assert run_batch(path, root)["refused"] == 1
    assert (root / "x.txt").read_text() == "outside"


def test_corrupt_stage_rejected_before_source_change(tmp_path):
    root, path = plan(tmp_path)
    stage = next((path.parent / "staged").iterdir())
    stage.write_text("bad")
    with pytest.raises(ValueError):
        run_batch(path, root)
    assert (root / "x.txt").read_text() == "old"


def test_cancel_marker(tmp_path):
    root, path = plan(tmp_path)
    (path.parent / "cancel").touch()
    assert run_batch(path, root)["cancelled"] == 1
    assert (root / "x.txt").read_text() == "old"


def test_append_without_generator_is_planned_hermetically(tmp_path):
    """A plan with no injected generator stages the hermetic append (TRDD-2DHO00TW)."""
    root = tmp_path / "root"
    root.mkdir(); (root / "x.txt").write_text("old")
    job = load_manifest({"version":1,"root":str(root),"include":["*.txt"],"exclude":[],"operations":[{"kind":"append","content":"x"}]})
    p = create_plan(job, tmp_path / "job")
    assert run_batch(p, root)["applied"] == 1
    assert (root / "x.txt").read_text() == "old\nx"
