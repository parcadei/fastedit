from __future__ import annotations

import hashlib
import json

import pytest

from fastedit.batch_manifest import load_manifest
from fastedit.batch_plan import create_plan, read_plan, validate_source_hash
from fastedit.batch_refactor import RenameEntry


def make_job(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "a.txt").write_text("old a\n", encoding="utf-8")
    (root / "b.txt").write_text("old b\n", encoding="utf-8")
    return root, load_manifest({
        "version": 1,
        "root": str(root),
        "include": ["*.txt"],
        "exclude": [],
        "operations": [{"kind": "literal_replace", "old": "old", "new": "new", "expected_count": 1}],
    })


def test_valid_two_file_plan_is_review_only_and_hashes_outputs(tmp_path):
    root, job = make_job(tmp_path)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    plan = create_plan(job, tmp_path / "job")
    entries = list(read_plan(plan, root))
    assert {entry["path"] for entry in entries} == {"a.txt", "b.txt"}
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    for entry in entries:
        staged = plan.parent / entry["staged_path"]
        assert hashlib.sha256(staged.read_bytes()).hexdigest() == entry["output_sha256"]
        assert validate_source_hash(root, entry)


def test_plan_rejects_root_mismatch(tmp_path):
    _root, job = make_job(tmp_path)
    other_root = tmp_path / "other"
    other_root.mkdir()
    plan = create_plan(job, tmp_path / "job")

    with pytest.raises(ValueError, match="incomplete or tampered plan"):
        list(read_plan(plan, other_root))

def rename_job(root, *, include=("*.py",), exclude=(), operations=None):
    return load_manifest({
        "version": 1, "root": str(root), "include": list(include), "exclude": list(exclude),
        "operations": operations or [{"kind": "rename_symbol", "definition_file": "a.py", "symbol": "target", "new_name": "renamed", "expected_total": 2}],
    })


def test_rename_plan_uses_real_adapter_entry_and_preserves_sources(tmp_path, monkeypatch):
    from fastedit import batch_refactor
    root = tmp_path / "rename-source"
    root.mkdir()
    originals = {"a.py": b"def target():\n    return 1\n", "b.py": b"from a import target\ntarget()\n"}
    for name, data in originals.items():
        (root / name).write_bytes(data)

    calls = []
    def adapter_plan(*args):
        calls.append(args)
        return iter([
            RenameEntry(name, hashlib.sha256(data).hexdigest(), data.replace(b"target", b"renamed"),
                        data.count(b"target"), (root / name).stat())
            for name, data in originals.items()
        ])
    monkeypatch.setattr(batch_refactor, "plan_symbol_rename", adapter_plan)
    job = rename_job(root, operations=[{
        "kind": "rename_symbol", "definition_file": "a.py", "symbol": "target",
        "new_name": "renamed", "expected_total": 3,
    }])
    plan = create_plan(job, tmp_path / "rename-job")
    entries = list(read_plan(plan, root))
    assert len(calls) == 1
    assert {entry["path"] for entry in entries} == set(originals)
    assert {name: (root / name).read_bytes() for name in originals} == originals
    for entry in entries:
        assert entry["sha256"] == hashlib.sha256(originals[entry["path"]]).hexdigest()
        assert entry["output_sha256"] == hashlib.sha256(originals[entry["path"]].replace(b"target", b"renamed")).hexdigest()
        assert validate_source_hash(root, entry)


def test_rename_expected_total_mismatch_refuses_before_plan_mutation(tmp_path, monkeypatch):
    from fastedit import batch_refactor
    root = tmp_path / "rename-source"
    root.mkdir()
    (root / "a.py").write_text("def target(): pass\n")
    calls = []
    monkeypatch.setattr(batch_refactor, "plan_symbol_rename", lambda *args: calls.append(args) or iter(()))
    job = rename_job(root, operations=[{
        "kind": "rename_symbol", "definition_file": "a.py", "symbol": "target",
        "new_name": "renamed", "expected_total": 2,
    }])
    job_dir = tmp_path / "job"
    with pytest.raises(ValueError, match="expected_total mismatch"):
        create_plan(job, job_dir)
    assert calls
    assert not job_dir.exists()


def test_rename_excluded_reference_refuses_before_plan_mutation(tmp_path, monkeypatch):
    from fastedit import batch_refactor
    root = tmp_path / "rename-source"
    root.mkdir()
    for name in ("a.py", "b.py"):
        (root / name).write_text("def target(): pass\n")
    calls = []
    monkeypatch.setattr(batch_refactor, "plan_symbol_rename", lambda *args: calls.append(args) or iter([
        RenameEntry("a.py", "x", b"renamed", 1, (root / "a.py").stat()),
        RenameEntry("b.py", "x", b"renamed", 1, (root / "b.py").stat()),
    ]))
    job = rename_job(root, include=("a.py",))
    job_dir = tmp_path / "job"
    with pytest.raises(ValueError, match="excluded"):
        create_plan(job, job_dir)
    assert calls
    assert not job_dir.exists()


def test_rename_mixed_operation_refuses_before_adapter(tmp_path, monkeypatch):
    from fastedit import batch_refactor
    root = tmp_path / "rename-source"
    root.mkdir()
    calls = []
    monkeypatch.setattr(batch_refactor, "plan_symbol_rename", lambda *args: calls.append(args))
    operations = [
        {"kind": "rename_symbol", "definition_file": "a.py", "symbol": "target", "new_name": "renamed", "expected_total": 2},
        {"kind": "append", "content": "x"},
    ]
    job = rename_job(root, operations=operations)
    with pytest.raises(ValueError, match="cannot be combined"):
        create_plan(job, tmp_path / "job")
    assert calls == []


def test_count_mismatch_refuses_file(tmp_path):
    root, job = make_job(tmp_path)
    (root / "a.txt").write_text("old old\n", encoding="utf-8")
    plan = create_plan(job, tmp_path / "job")
    entries = list(read_plan(plan, root))
    assert any(entry["path"] == "a.txt" and entry["status"] == "refused" and entry["refusals"][0]["reason"] == "expected_count_mismatch" for entry in entries)


@pytest.mark.parametrize("tamper", ["entry", "footer"])
def test_tampered_jsonl_or_footer_fails(tmp_path, tamper):
    root, job = make_job(tmp_path)
    plan = create_plan(job, tmp_path / "job")
    lines = plan.read_text(encoding="utf-8").splitlines()
    if tamper == "entry":
        item = json.loads(lines[0])  # ubs:ignore -- a decode error must fail the test, not be caught
        item["path"] = "changed.txt"
        lines[0] = json.dumps(item, sort_keys=True, separators=(",", ":"))
    else:
        footer = json.loads(lines[-1])  # ubs:ignore -- a decode error must fail the test, not be caught
        footer["count"] += 1
        lines[-1] = json.dumps(footer, sort_keys=True, separators=(",", ":"))
    plan.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_plan(plan, root))


def test_incomplete_plan_fails(tmp_path):
    root, job = make_job(tmp_path)
    plan = create_plan(job, tmp_path / "job")
    plan.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete or tampered"):
        list(read_plan(plan, root))


def test_source_hash_helper_detects_change(tmp_path):
    root, job = make_job(tmp_path)
    entry = next(item for item in read_plan(create_plan(job, tmp_path / "job"), root) if item["path"] == "a.txt")
    (root / "a.txt").write_text("changed\n", encoding="utf-8")
    assert not validate_source_hash(root, entry)


def test_staged_path_traversal_is_refused(tmp_path):
    root, job = make_job(tmp_path)
    plan = create_plan(job, tmp_path / "job")
    lines = plan.read_text(encoding="utf-8").splitlines()
    item = json.loads(lines[0])  # ubs:ignore -- a decode error must fail the test, not be caught
    item["staged_path"] = "../outside"
    lines[0] = json.dumps(item, sort_keys=True, separators=(",", ":"))
    plan.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_plan(plan, root))



def test_create_plan_refuses_existing_directory_without_modifying_it(tmp_path):
    _, job = make_job(tmp_path)
    job_dir = tmp_path / "job"
    plan = create_plan(job, job_dir)
    plan_before = plan.read_bytes()
    metadata = job_dir / "job.json"
    metadata_before = metadata.read_bytes()

    with pytest.raises(FileExistsError):
        create_plan(job, job_dir)

    assert plan.read_bytes() == plan_before
    assert metadata.read_bytes() == metadata_before


def test_mixed_literal_replace_and_append_rejected_without_writes(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    source = root / "a.txt"
    original = b"old source\n"
    source.write_bytes(original)
    job = load_manifest({
        "version": 1,
        "root": str(root),
        "include": ["*.txt"],
        "exclude": [],
        "operations": [
            {"kind": "literal_replace", "old": "old", "new": "new", "expected_count": 1},
            {"kind": "append", "content": "tail"},
        ],
    })
    job_dir = tmp_path / "job"

    with pytest.raises(ValueError, match="Boundary operations require a separate reviewed job"):
        create_plan(job, job_dir)

    assert not job_dir.exists()
    assert source.read_bytes() == original
