from __future__ import annotations

import json
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path

import pytest

from fastedit.batch_manifest import iter_files, load_manifest

ROOT = Path(__file__).resolve().parents[1]


def _cli(tmp_path: Path):
    env = os.environ.copy()
    env.update({
        "FASTEDIT_BACKUP_DIR": str(tmp_path / "backups"),
        "FASTEDIT_LOCK_DIR": str(tmp_path / "locks"),
        "FASTEDIT_HUB_DIR": str(tmp_path / "hub"),
        "FASTEDIT_NO_UPDATE_CHECK": "1",
        "HOME": str(tmp_path / "home"),
    })

    def run(*args: object, expected: int = 0):
        result = subprocess.run(
            [sys.executable, "-m", "fastedit", "job", *map(str, args)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60, check=False,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        if expected:
            return result
        return json.loads(result.stdout.strip().splitlines()[-1])

    return run


@pytest.mark.parametrize(
    ("operation", "original", "expected"),
    [
        ({"kind": "literal_replace", "old": "TOKEN", "new": "DONE", "expected_count": 1}, b"left TOKEN right\n", b"left DONE right\n"),
        ({"kind": "insert_before", "anchor": "MARK", "content": "NEW", "expected_count": 1}, b"left MARK right\n", b"left NEWMARK right\n"),
        ({"kind": "insert_after", "anchor": "MARK", "content": "NEW", "expected_count": 1}, b"left MARK right\n", b"left MARKNEW right\n"),
        ({"kind": "delete_block", "old": "REMOVE", "expected_count": 1}, b"left REMOVE right\n", b"left  right\n"),
    ],
)
def test_exact_operation_cli_lifecycle_over_1000_files(tmp_path, operation, original, expected):
    root = tmp_path / "tree"
    root.mkdir()
    paths = [root / f"file-{i:04}.txt" for i in range(1000)]
    for path in paths:
        path.write_bytes(original)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [], "operations": [operation]}))
    job = tmp_path / "job"
    run = _cli(tmp_path)

    planned = run("plan", manifest, "--out", job)
    assert planned["planned"] == 1000 and planned["refused"] == 0
    assert all(path.read_bytes() == original for path in paths)
    assert run("apply", job)["applied"] == 1000
    assert all(path.read_bytes() == expected for path in paths)
    assert run("resume", job).get("applied", 0) == 0
    assert all(path.read_bytes() == expected for path in paths)
    assert run("rollback", job)["rolled_back"] == 1000
    assert all(path.read_bytes() == original for path in paths)


def test_streaming_discovery_10000_files_stays_below_64_mib(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    for i in range(10_000):
        (root / f"{i:05}.txt").write_bytes(b"x")
    job = load_manifest({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                         "operations": [{"kind": "literal_replace", "old": "x", "new": "y", "expected_count": 1}]})
    tracemalloc.start()
    count = sum(1 for _ in iter_files(job))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert count == 10_000
    assert peak < 64 * 1024 * 1024


def test_expected_count_failure_is_truthful_partial_cli_result(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    paths = [root / f"file-{i:04}.txt" for i in range(1000)]
    for path in paths:
        path.write_bytes(b"before\n")
    paths[517].write_bytes(b"not present\n")
    originals = [path.read_bytes() for path in paths]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "root": str(root), "include": ["*.txt"], "exclude": [],
                                    "operations": [{"kind": "literal_replace", "old": "before", "new": "after", "expected_count": 1}]}))
    run = _cli(tmp_path)
    planned = run("plan", manifest, "--out", tmp_path / "job", expected=1)
    plan_output = json.loads(planned.stdout.strip().splitlines()[-1])
    assert plan_output["refused"] == 1 and plan_output["planned"] == 999
    result = run("apply", tmp_path / "job", expected=1)
    statuses = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert statuses
    counts = statuses[-1]
    assert counts.get("applied") == 999 and counts.get("refused") == 1
    assert sum(path.read_bytes() == b"after\n" for path in paths) == 999
    assert paths[517].read_bytes() == originals[517]
