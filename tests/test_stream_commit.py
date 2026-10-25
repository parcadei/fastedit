from __future__ import annotations

import hashlib
import os
import stat
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import pytest

from fastedit.mcp.backup import BackupStore, ConcurrentModificationError
from fastedit.stream_commit import commit_insertion

SIZE = 100 * 1024 * 1024
CHUNK = b"0123456789abcdef" * 4096


def make_source(path: Path, size: int = SIZE) -> str:
    digest = hashlib.sha256()
    remaining = size
    with path.open("wb") as stream:
        while remaining:
            block = CHUNK[: min(len(CHUNK), remaining)]
            stream.write(block)
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(65536):
            digest.update(block)
    return digest.hexdigest()


@pytest.mark.parametrize("offset", [SIZE // 2, SIZE])
def test_streaming_insert_and_backup(tmp_path: Path, offset: int) -> None:
    source = tmp_path / "source.bin"
    expected_digest = make_source(source)
    os.chmod(source, 0o754)
    original_stat = source.stat()
    insertion = b"inserted payload"
    expected = hashlib.sha256()
    with source.open("rb") as stream:
        remaining = offset
        while remaining:
            block = stream.read(min(65536, remaining))
            expected.update(block)
            remaining -= len(block)
        expected.update(insertion)
        while block := stream.read(65536):
            expected.update(block)
    backup_dir = tmp_path / "backups"
    tracemalloc.start()
    try:
        backup = commit_insertion(
            source, offset, insertion, expected_digest, original_stat,
            backup_dir=BackupStoreAt(backup_dir),
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 32 * 1024 * 1024
    assert hash_file(source) == expected.hexdigest()
    assert stat.S_IMODE(source.stat().st_mode) == 0o754
    assert hash_file(backup) == expected_digest


def BackupStoreAt(path: Path) -> BackupStore:
    store = BackupStore()
    store._dir = path
    path.mkdir()
    return store


def test_digest_mismatch_refuses_without_changing_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"unchanged source")
    original = source.read_bytes()
    with pytest.raises(ConcurrentModificationError):
        commit_insertion(source, 2, b"x", "0" * 64, source.stat(), backup_dir=BackupStoreAt(tmp_path / "backups"))
    assert source.read_bytes() == original


def test_partial_os_write_is_completed(tmp_path: Path) -> None:
    source = tmp_path / "source"
    digest = make_source(source, 200_000)
    expected = source.read_bytes()
    insertion = b"partial-write-test"
    real_write = os.write

    def partial_write(fd: int, data: bytes) -> int:
        return real_write(fd, data[: max(1, len(data) // 3)])

    with patch("fastedit.io_utils.os.write", side_effect=partial_write):
        commit_insertion(source, 100_000, insertion, digest, source.stat(), backup_dir=BackupStoreAt(tmp_path / "backups"))
    assert source.read_bytes() == expected[:100_000] + insertion + expected[100_000:]


def test_owned_temp_is_removed_on_failure(tmp_path: Path) -> None:
    source = tmp_path / "source"
    digest = make_source(source, 200_000)
    before = set(tmp_path.iterdir())
    with (
        patch("fastedit.stream_commit.os.replace", side_effect=OSError("replace failed")),
        pytest.raises(OSError, match="replace failed"),
    ):
        commit_insertion(source, 100_000, b"x", digest, source.stat(), backup_dir=BackupStoreAt(tmp_path / "backups"))
    assert set(tmp_path.iterdir()) == before | {tmp_path / "backups"}
    assert not list(tmp_path.glob(".source.*.tmp"))
