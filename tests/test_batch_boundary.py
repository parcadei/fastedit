from __future__ import annotations

import hashlib

import pytest

from fastedit.batch_execute import run_batch
from fastedit.batch_manifest import load_manifest
from fastedit.batch_plan import create_plan, read_plan


@pytest.mark.parametrize("kind", ["append", "prepend"])
def test_boundary_generator_plans_append_and_prepend_and_applies_once(tmp_path, kind):
    root = tmp_path / "source"
    root.mkdir()
    originals = {}
    for index in range(10):
        name = f"{index}.txt"
        originals[name] = f"original {index}\n".encode()
        (root / name).write_bytes(originals[name])
    job = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                         "operations": [{"kind": kind, "content": "payload"}]})

    def generate(source_path, payload, operation, original_bytes):
        original = original_bytes.decode()
        return ((original + payload + "\n") if operation == "append" else (payload + "\n" + original)).encode()

    plan = create_plan(job, tmp_path / f"job-{kind}", boundary_generator=generate)
    entries = list(read_plan(plan, root))
    assert len(entries) == 10
    assert all(item["status"] == "planned" for item in entries)
    assert all(hashlib.sha256((plan.parent / item["staged_path"]).read_bytes()).hexdigest() == item["output_sha256"] for item in entries)
    assert {path.name: path.read_bytes() for path in root.iterdir()} == originals
    assert run_batch(plan, root)["applied"] == 10
    assert run_batch(plan, root, resume=True)["unchanged"] == 10
    for name, original in originals.items():
        expected = original + b"payload\n" if kind == "append" else b"payload\n" + original
        assert (root / name).read_bytes() == expected


def test_default_generator_plans_and_callback_errors_refuse(tmp_path):
    """Without an injected generator the plan is hermetic; a failing injected generator refuses."""
    root = tmp_path / "source"
    root.mkdir()
    (root / "a.txt").write_text("base\n")
    job = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                         "operations": [{"kind": "append", "content": "x"}]})
    plan = create_plan(job, tmp_path / "default")
    default = list(read_plan(plan, root))
    assert default[0]["status"] == "planned", default
    assert (plan.parent / default[0]["staged_path"]).read_bytes() == b"base\nx\n"
    error = list(read_plan(create_plan(job, tmp_path / "error", boundary_generator=lambda *args: (_ for _ in ()).throw(RuntimeError("callback failed"))), root))
    assert error[0]["status"] == "refused"
    assert (root / "a.txt").read_text() == "base\n"


def test_boundary_generator_refuses_if_it_mutates_original(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    original = b"base\n"
    (root / "a.txt").write_bytes(original)
    job = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                         "operations": [{"kind": "append", "content": "x"}]})

    def mutate_source(source_path, payload, operation, original_bytes):
        source_path.write_bytes(b"changed\n")
        return original_bytes + b"x\n"

    entry = next(read_plan(create_plan(job, tmp_path / "mutating", boundary_generator=mutate_source), root))
    assert entry["status"] == "refused"
    assert entry["refusals"][0]["reason"] == "source_changed_during_boundary_generation"
    assert (root / "a.txt").read_bytes() == b"changed\n"


@pytest.mark.parametrize("kind", ["append", "prepend"])
def test_default_generator_batch_e2e(tmp_path, kind):
    """The hermetic default plans, applies once and resumes as unchanged, with no model."""
    root = tmp_path / "source"
    root.mkdir()
    originals = {"one.txt": b"existing\n", "two.txt": b"other\n"}
    for name, content in originals.items():
        (root / name).write_bytes(content)
    job = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                         "operations": [{"kind": kind, "content": "payload"}]})
    plan = create_plan(job, tmp_path / f"job-{kind}")
    entries = list(read_plan(plan, root))
    assert len(entries) == 2
    assert all(entry["status"] == "planned" for entry in entries), entries
    assert not (plan.parent / "model-budget.json").exists()
    assert run_batch(plan, root)["applied"] == 2
    assert run_batch(plan, root, resume=True)["unchanged"] == 2
    for name, original in originals.items():
        expected = original + b"payload\n" if kind == "append" else b"payload\n" + original
        assert (root / name).read_bytes() == expected


@pytest.mark.parametrize(
    ("filename", "original", "kind", "payload"),
    [
        ("notes.md", b"# Notes\n\n- one\n", "append", "- two"),
        ("crlf.txt", b"first\r\nsecond", "append", "third"),
        ("doc.md", "# Titolo\n\n- caffè\n".encode(), "append", "- tè"),
        ("mod.py", b"import os\n", "prepend", "import sys"),
    ],
)
def test_batch_bytes_match_fastedit_append(tmp_path, filename, original, kind, payload):
    """A batch plan stages exactly the bytes `fastedit append`/`prepend` writes to the same file."""
    from fastedit.inference.boundary_edit import edit_boundary

    root = tmp_path / "source"
    root.mkdir()
    (root / filename).write_bytes(original)
    job = load_manifest({"version": 1, "root": str(root), "include": [filename], "exclude": [],
                         "operations": [{"kind": kind, "content": payload}]})
    plan = create_plan(job, tmp_path / "job")
    entry = next(read_plan(plan, root))
    assert entry["status"] == "planned", entry
    staged = (plan.parent / entry["staged_path"]).read_bytes()
    twin = tmp_path / "twin" / filename
    twin.parent.mkdir()
    twin.write_bytes(original)
    edit_boundary(twin, payload, kind)
    assert staged == twin.read_bytes()


@pytest.mark.parametrize(
    ("filename", "original", "payload", "candidate"),
    [
        ("broken.py", b"def valid():\n    return 1\n", "def broken(:", b"def valid():\n    return 1\ndef broken(:\n"),
        ("duplicate.toml", b"[tool]\nvalue = 1\n", "[tool]\nvalue = 2", b"[tool]\nvalue = 1\n[tool]\nvalue = 2\n"),
    ],
)
def test_boundary_generator_refuses_invalid_syntax_without_staging(
    tmp_path, filename, original, payload, candidate
):
    root = tmp_path / "source"
    root.mkdir()
    source = root / filename
    source.write_bytes(original)
    job = load_manifest({
        "version": 1, "root": str(root), "include": [filename], "exclude": [],
        "operations": [{"kind": "append", "content": payload}],
    })

    entry = next(read_plan(create_plan(
        job, tmp_path / "job", boundary_generator=lambda *_: candidate
    ), root))

    assert entry["status"] == "refused"
    assert entry["refusals"]
    assert source.read_bytes() == original
    assert "staged_path" not in entry
    assert list((tmp_path / "job" / "staged").iterdir()) == []


def test_boundary_generator_accepts_valid_python_syntax(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    original = b"def valid():\n    return 1\n"
    source = root / "valid.py"
    source.write_bytes(original)
    job = load_manifest({
        "version": 1, "root": str(root), "include": ["*.py"], "exclude": [],
        "operations": [{"kind": "append", "content": "def added():\n    return 2"}],
    })
    candidate = original + b"def added():\n    return 2\n"

    entry = next(read_plan(create_plan(
        job, tmp_path / "job", boundary_generator=lambda *_: candidate
    ), root))

    assert entry["status"] == "planned"
    assert (tmp_path / "job" / entry["staged_path"]).read_bytes() == candidate
    assert source.read_bytes() == original
