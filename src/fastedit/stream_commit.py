from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from pathlib import Path

from .io_utils import write_all
from .mcp.backup import (
    BackupStore,
    ConcurrentModificationError,
    _fsync_directory,
    _refuse_if_changed_on_disk,
)


def commit_insertion(
    path: str | Path,
    insertion_offset: int,
    inserted_bytes: bytes,
    expected_digest: str,
    expected_stat: os.stat_result,
    backup_dir=None,
    original_mode: int | None = None,
) -> Path:
    """Atomically insert bytes after validating and durably backing up source."""
    target = Path(path)
    before = os.stat(target)
    if (before.st_size, before.st_mtime_ns) != (expected_stat.st_size, expected_stat.st_mtime_ns):
        raise ConcurrentModificationError(f"{target}: file changed on disk; nothing was written")
    if not 0 <= insertion_offset <= before.st_size:
        raise ValueError("insertion offset is outside source")
    store = backup_dir if isinstance(backup_dir, BackupStore) else BackupStore()
    digest = hashlib.sha256()
    # Hash and verify the source before durable backup; BackupStore copies it without loading it whole.
    with open(target, "rb") as source:
        opened_stat = os.fstat(source.fileno())
        if (opened_stat.st_size, opened_stat.st_mtime_ns) != (expected_stat.st_size, expected_stat.st_mtime_ns):
            raise ConcurrentModificationError(f"{target}: file changed on disk; nothing was written")
        while chunk := source.read(65536):
            digest.update(chunk)
    if digest.hexdigest() != expected_digest:
        raise ConcurrentModificationError(f"{target}: source digest changed; nothing was written")
    after_hash = os.stat(target)
    if (after_hash.st_size, after_hash.st_mtime_ns) != (expected_stat.st_size, expected_stat.st_mtime_ns):
        raise ConcurrentModificationError(f"{target}: file changed on disk; nothing was written")
    backup = store.save_file(str(target), target)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    closed = False
    try:
        with open(target, "rb") as source:
            copied_hash = hashlib.sha256()
            remaining = insertion_offset
            insertion_written = insertion_offset == 0
            if insertion_written:
                write_all(fd, inserted_bytes)
            while chunk := source.read(65536):
                copied_hash.update(chunk)
                if remaining:
                    piece = chunk[:remaining]
                    remaining -= len(piece)
                    write_all(fd, piece)
                    if remaining == 0:
                        write_all(fd, inserted_bytes)
                        insertion_written = True
                    write_all(fd, chunk[len(piece):])
                    continue
                write_all(fd, chunk)
            if not insertion_written:
                write_all(fd, inserted_bytes)
            if copied_hash.hexdigest() != expected_digest:
                raise ConcurrentModificationError(f"{target}: source changed while copying")
        os.fchmod(fd, stat.S_IMODE(original_mode if original_mode is not None else before.st_mode))
        os.fsync(fd)
        closed = True
        os.close(fd)
        _refuse_if_changed_on_disk(target, expected_stat)
        current = os.stat(target)
        if (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino):
            raise ConcurrentModificationError(f"{target}: target identity changed; nothing was written")
        os.replace(tmp, target)
        _fsync_directory(target.parent)
        return backup
    except BaseException:
        if not closed:
            with __import__('contextlib').suppress(OSError):
                os.close(fd)
        with __import__('contextlib').suppress(OSError):
            os.unlink(tmp)
        raise
