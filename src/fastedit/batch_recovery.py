from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .batch_execute import CANCEL_NAME, JOURNAL_NAME, _event, _job_lock
from .file_lock import acquire_edit_lock
from .mcp.backup import _atomic_write


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _events(journal: Path) -> list[dict[str, Any]]:
    if not journal.exists():
        return []
    return [json.loads(line) for line in journal.read_text().splitlines() if line]


def recover_batch(job_dir: str | Path, root: str | Path) -> dict[str, int]:
    """Safely roll back journaled batch writes; never overwrite external edits."""
    job = Path(job_dir).resolve(strict=True)
    root_path = Path(root).resolve(strict=True)
    lock_fd = _job_lock(job)
    counts: Counter[str] = Counter()
    try:
        records: dict[str, dict[str, Any]] = {}
        for event in _events(job / JOURNAL_NAME):
            kind = event.get("type")
            if kind in {"prepared", "applied", "rollback-prepared", "rolled-back"}:
                key = event["path"]
                records[key] = {**records.get(key, {}), **event}
        for relative, record in records.items():
            if record.get("type") == "rolled-back":
                counts["rolled_back"] += 1
                continue
            if record.get("type") == "rollback-prepared":
                source = root_path / relative
                if _sha(source.read_bytes()) == record.get("original_sha256"):
                    _event(job / JOURNAL_NAME, {"type": "rolled-back", "path": relative})
                    counts["rolled_back"] += 1
                    continue
            if record.get("type") not in {"applied", "prepared", "rollback-prepared"}:
                continue
            source = root_path / relative
            backup_rel = record.get("backup")
            original_hash, output_hash, mode = record.get("original_sha256"), record.get("output_sha256"), record.get("mode")
            if not backup_rel or not original_hash or not output_hash or mode is None:
                counts["refused"] += 1
                continue
            with ExitStack() as stack:
                stack.enter_context(acquire_edit_lock(source))
                with source.open("rb") as stream:
                    current_stat = os.fstat(stream.fileno())
                    current = stream.read()
                if _sha(current) != output_hash:
                    counts["refused"] += 1
                    continue
                backup = (job / backup_rel).resolve(strict=True)
                if not backup.is_relative_to(job) or _sha(backup.read_bytes()) != original_hash:
                    counts["failed"] += 1
                    continue
                original = backup.read_bytes()
                _event(job / JOURNAL_NAME, {"type": "rollback-prepared", "path": relative,
                       "original_sha256": original_hash, "output_sha256": output_hash,
                       "backup": backup_rel, "mode": mode})
                _atomic_write(source, original, backups=None, expected_stat=current_stat)
                os.chmod(source, mode)
                _event(job / JOURNAL_NAME, {"type": "rolled-back", "path": relative})
                counts["rolled_back"] += 1
        return {key: counts[key] for key in ("rolled_back", "refused", "failed")}
    finally:
        import fcntl
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def status_batch(job_dir: str | Path) -> dict[str, int]:
    return dict(Counter(event.get("type", "unknown") for event in _events(Path(job_dir) / JOURNAL_NAME)))


def cancel_batch(job_dir: str | Path) -> None:
    (Path(job_dir) / CANCEL_NAME).write_text("cancel")
