from __future__ import annotations

import hashlib
import json

import pytest

from fastedit.batch_manifest import load_manifest
from fastedit.batch_plan import create_plan, read_plan, validate_source_hash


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
        item = json.loads(lines[0])
        item["path"] = "changed.txt"
        lines[0] = json.dumps(item, sort_keys=True, separators=(",", ":"))
    else:
        footer = json.loads(lines[-1])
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
    item = json.loads(lines[0])
    item["staged_path"] = "../outside"
    lines[0] = json.dumps(item, sort_keys=True, separators=(",", ":"))
    plan.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_plan(plan, root))
