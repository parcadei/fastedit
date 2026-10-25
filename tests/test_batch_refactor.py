from __future__ import annotations

import os
import shutil

import pytest

from fastedit import batch_refactor as adapter
from fastedit.batch_execute import run_batch
from fastedit.batch_manifest import load_manifest
from fastedit.batch_plan import create_plan
from fastedit.inference.rename import RenameAnalysisError


def test_plan_is_dry_run_and_returns_unique_definition_and_caller(tmp_path, monkeypatch):
    (tmp_path / "source.py").write_text("def target():\n    return 1\n")
    (tmp_path / "caller.py").write_text("from source import target\ntarget()\n")
    calls = []

    def plan(root, old, new, **kwargs):
        calls.append((root, old, new))
        result = {}
        for path in (tmp_path / "source.py", tmp_path / "caller.py"):
            raw = path.read_bytes()
            stat = path.stat()
            result[path] = (raw.decode().replace("target", "renamed"), 1, 0, stat)
        return result

    monkeypatch.setattr(adapter, "do_cross_file_rename", plan)
    entries = list(adapter.plan_symbol_rename(tmp_path, "source.py", "target", "renamed"))
    assert len(calls) == 1
    assert {entry.path for entry in entries} == {"source.py", "caller.py"}
    assert (tmp_path / "source.py").read_text().startswith("def target")


def test_duplicate_definition_refused_before_cross_scan(tmp_path):
    (tmp_path / "a.py").write_text("def target(): pass\n")
    (tmp_path / "b.py").write_text("def target(): pass\n")
    with pytest.raises(adapter.BatchRenameError, match="another definition"):
        adapter.plan_symbol_rename(tmp_path, "a.py", "target", "renamed")


def test_missing_tldr_strict_failure_propagates(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("def target(): pass\n")

    def fail(*args, **kwargs):
        raise RenameAnalysisError("tldr unavailable")

    monkeypatch.setattr(adapter, "do_cross_file_rename", fail)
    with pytest.raises(RenameAnalysisError, match="tldr unavailable"):
        adapter.plan_symbol_rename(tmp_path, "a.py", "target", "renamed")


def test_actual_tldr_fastedit_rename_and_rollback(tmp_path, monkeypatch):
    """Exercise the installed tldr engine and the real batch apply/rollback."""
    tldr = shutil.which("tldr")
    assert tldr, "Acceptance prerequisite missing: install tldr and put it on PATH"

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = 'fastedit-rename-e2e'\nversion = '0.0.0'\n")
    defs = project / "defs.py"
    caller = project / "caller.py"
    defs.write_text('def fastedit_rename_probe():\n    return "fastedit_rename_probe"  # fastedit_rename_probe\n')
    caller.write_text('from defs import fastedit_rename_probe\nfastedit_rename_probe()\n')
    originals = {path: path.read_bytes() for path in (defs, caller)}
    monkeypatch.setenv("FASTEDIT_HUB", str(project / ".hub"))
    monkeypatch.setenv("FASTEDIT_HOME", str(project / ".fastedit"))
    monkeypatch.setenv("FASTEDIT_TMPDIR", str(project / ".tmp"))
    monkeypatch.setenv("TMPDIR", str(project / ".tmp"))
    (project / ".tmp").mkdir()
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(project / ".local" / "bin"), os.environ["PATH"]))
    env["TLDR_BIN"] = tldr
    try:
        entries = list(adapter.plan_symbol_rename(project, "defs.py", "fastedit_rename_probe", "fastedit_renamed_probe"))
    except RenameAnalysisError as exc:
        pytest.fail(f"Actual tldr rename engine failed: {exc}")
    assert len(entries) == 2
    manifest = load_manifest({
        "version": 1,
        "root": str(project),
        "include": ["*.py"],
        "exclude": [],
        "operations": [{
            "kind": "rename_symbol",
            "definition_file": "defs.py",
            "symbol": "fastedit_rename_probe",
            "new_name": "fastedit_renamed_probe",
            "expected_total": 3,
        }],
    })
    plan = create_plan(manifest, project / ".batch")
    run_batch(plan, project)
    changed_defs = defs.read_text()
    changed_caller = caller.read_text()
    assert "def fastedit_renamed_probe()" in changed_defs
    assert 'return "fastedit_rename_probe"  # fastedit_rename_probe' in changed_defs
    assert "from defs import fastedit_renamed_probe" in changed_caller
    assert "fastedit_renamed_probe()" in changed_caller
    from fastedit.batch_recovery import recover_batch
    recover_batch(project / ".batch", project)
    assert {path: path.read_bytes() for path in originals} == originals