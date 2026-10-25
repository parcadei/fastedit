from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
from llm_fixtures import resolve_real_model_path

from fastedit.inference.boundary_edit import edit_boundary
from fastedit.mcp.backup import BackupStore

SIZE = 100 * 1024 * 1024
LINE = b"ordinary generated text\n"
TAIL = b"".join(f"unique-tail-{index:02d}\n".encode() for index in range(1, 11))
INSERTED = b"inserted marker\n"


def _chunks(path: Path, chunk_size: int = 1024 * 1024):
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            yield chunk


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    for chunk in _chunks(path):
        digest.update(chunk)
    return digest.hexdigest()


def _make_source(path: Path) -> tuple[hashlib._Hash, int]:
    filler_budget = SIZE - len(TAIL)
    digest = hashlib.sha256()
    chunk = LINE * 4096
    remaining = filler_budget
    with path.open("wb") as output:
        while remaining:
            part = chunk[: min(len(chunk), remaining)]
            output.write(part)
            digest.update(part)
            remaining -= len(part)
        output.write(TAIL)
        digest.update(TAIL)
    return digest, filler_budget + len(TAIL)


def _assert_edited_and_backed_up(
    target: Path, original_hash: hashlib._Hash, original_size: int,
    backup_dir: Path | None = None,
) -> None:
    expected_hash = original_hash.copy()
    expected_hash.update(INSERTED)
    assert target.stat().st_size == original_size + len(INSERTED)
    assert _digest(target) == expected_hash.hexdigest()

    backup_root = backup_dir if backup_dir is not None else BackupStore()._dir
    backups = [path for path in backup_root.rglob("*") if path.is_file()]
    assert backups, "large boundary edit should preserve an original backup"
    assert any(_digest(path) == original_hash.hexdigest() for path in backups)


def test_large_text_append_streams_and_preserves_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "large.txt"
    original_hash, original_size = _make_source(target)
    original_read_bytes = Path.read_bytes

    def guarded_read_bytes(path: Path) -> bytes:
        if path == target:
            raise AssertionError("large source must not be read with Path.read_bytes")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)

    def generate(context: bytes, payload: str, operation: str, diagnostic: str | None) -> bytes:
        assert len(context) <= 1024
        assert operation == "append"
        assert payload == "inserted marker"
        return context + INSERTED

    result = edit_boundary(target, "inserted marker", "append", generate=generate)

    assert result.inserted == INSERTED
    _assert_edited_and_backed_up(target, original_hash, original_size)


@pytest.mark.llm
@pytest.mark.stress
def test_real_model_large_append(tmp_path: Path) -> None:
    if os.environ.get("FASTEDIT_RUN_STRESS") != "1":
        pytest.skip("set FASTEDIT_RUN_STRESS=1 to run 100 MiB model stress test")

    target = tmp_path / "real-model-large.txt"
    original_hash, original_size = _make_source(target)
    model_path = resolve_real_model_path()
    cache_dir = tmp_path / "model-cache"
    env = os.environ.copy()
    env["FASTEDIT_BACKUP_DIR"] = str(tmp_path / "backups")
    env["FASTEDIT_LOCK_DIR"] = str(tmp_path / "locks")
    env["FASTEDIT_HUB_DIR"] = str(tmp_path / "hub")
    command = [
        sys.executable,
        "-m",
        "fastedit",
        "append",
        str(target),
        "--content",
        "inserted marker",
        "--model-path",
        str(model_path),
        "--cache-dir",
        str(cache_dir),
        "--timeout",
        "30",
    ]
    subprocess.run(command, check=True, cwd=Path(__file__).parents[1], env=env, timeout=45)
    _assert_edited_and_backed_up(
        target,
        original_hash,
        original_size,
        Path(env["FASTEDIT_BACKUP_DIR"]),
    )