from __future__ import annotations

import hashlib
import json
import tracemalloc

import pytest

from fastedit.batch_plan import read_plan


def _write_streaming_plan(path, root, count: int) -> None:
    metadata = {
        "version": 1,
        "root": str(root.resolve()),
        "fingerprint": "streaming-test",
    }
    metadata_bytes = (json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    (path.parent / "job.json").write_bytes(metadata_bytes)

    digest = hashlib.sha256()
    with path.open("wb") as stream:
        for index in range(count):
            source = f"source-{index}.txt"
            entry = {
                "path": source,
                "sha256": hashlib.sha256(f"content-{index}".encode()).hexdigest(),
                "size": 0,
                "mode": 0o644,
                "codec": "utf-8",
                "status": "refused",
                "refusals": [{"reason": "expected_count_mismatch"}],
                "staged_path": None,
                "output_sha256": None,
                "preview": "",
            }
            line = (json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
            stream.write(line)
            digest.update(line)
        footer = {
            "type": "footer",
            "count": count,
            "plan_sha256": digest.hexdigest(),
            "job_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        }
        if not path.with_suffix(".corrupt").exists():
            stream.write((json.dumps(footer, sort_keys=True, separators=(",", ":")) + "\n").encode())
        else:
            footer["count"] += 1
            stream.write((json.dumps(footer, sort_keys=True, separators=(",", ":")) + "\n").encode())


def test_read_plan_streams_ten_thousand_records_with_bounded_memory(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    plan = tmp_path / "job" / "plan.jsonl"
    plan.parent.mkdir()
    _write_streaming_plan(plan, root, 10_000)

    tracemalloc.start()
    try:
        entries = list(read_plan(plan, root))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(entries) == 10_000
    assert all(entry["status"] == "refused" for entry in entries)
    assert peak < 16 * 1024 * 1024


def test_read_plan_rejects_corrupt_footer_before_first_yield(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    plan = tmp_path / "job" / "plan.jsonl"
    plan.parent.mkdir()
    plan.with_suffix(".corrupt").touch()
    _write_streaming_plan(plan, root, 10_000)

    records = read_plan(plan, root)
    with pytest.raises(ValueError, match="incomplete or tampered plan"):
        next(records)
