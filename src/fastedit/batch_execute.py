from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .batch_plan import read_plan
from .file_lock import FileLockedError, acquire_edit_lock

JOURNAL_NAME = "journal.jsonl"
CANCEL_NAME = "cancel"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _event(path: Path, event: dict[str, Any], callback=None) -> None:
    with path.open("ab") as stream:
        stream.write(json.dumps(event, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    if callback:
        callback(event)


def _job_lock(directory: Path):
    # Kernel-owned flock on a permanent journal-adjacent rendezvous file.
    import fcntl
    fd = os.open(directory / ".executor.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise RuntimeError("batch job is already running")
    return fd


def run_batch(plan_path: str | Path, root: str | Path, *, workers: int = 1,
              max_file_size: int = 8 * 1024 * 1024, resume: bool = False,
              before_replace=None, after_replace=None, after_journal_fsync=None) -> dict[str, int]:
    """Apply a verified plan serially; each source replacement is independent.

    The path identity/size/mtime check immediately before replace narrows the
    external-writer race, but cannot eliminate a write between that check and
    the atomic rename. The held edit lock coordinates fastedit writers only.
    """
    if workers != 1:
        raise ValueError("only workers=1 is supported")
    plan = Path(plan_path).resolve(strict=True)
    job = plan.parent
    journal = job / JOURNAL_NAME
    if journal.exists() and not resume:
        raise ValueError("journal exists; use resume=True")
    lock_fd = _job_lock(job)
    counts: Counter[str] = Counter()
    try:
        if resume:
            (job / CANCEL_NAME).unlink(missing_ok=True)
        # read_plan fully validates the whole plan before any source can mutate.
        entries = list(read_plan(plan, root))
        prior: dict[str, dict[str, Any]] = {}
        if journal.exists():
            for line in journal.read_text().splitlines():
                event = json.loads(line)
                if event.get("type") in {"prepared", "applied", "refused", "failed"}:
                    path_key = event["path"]
                    previous = prior.get(path_key, {})
                    # Terminal outcomes must not discard durable preparation metadata.
                    prior[path_key] = {**previous, **event}
                    if event.get("type") == "failed" and previous.get("type") == "prepared":
                        prior[path_key]["type"] = "prepared"
        for entry in entries:
            relative = entry["path"]
            if entry["status"] != "planned":
                counts["refused"] += 1
                continue
            source = Path(root).resolve(strict=True) / relative
            if source.stat().st_size > max_file_size:
                _event(journal, {"type":"refused", "path":relative, "reason":"file_exceeds_size_budget"}, after_journal_fsync)
                counts["refused"] += 1
                continue
            if (job / CANCEL_NAME).exists():
                counts["cancelled"] += 1
                break
            try:
                with ExitStack() as stack:
                    stack.enter_context(acquire_edit_lock(source))
                    with source.open("rb+") as source_stream:
                        source_fd = source_stream.fileno()
                        snapshot = os.fstat(source_fd)
                        if not stat.S_ISREG(snapshot.st_mode):
                            raise RuntimeError("source is not a regular file")
                        if snapshot.st_size > max_file_size:
                            raise RuntimeError("file_exceeds_size_budget")
                        original = source_stream.read(max_file_size + 1)
                        after_read = os.fstat(source_fd)
                    if len(original) > max_file_size:
                        _event(journal, {"type":"refused", "path":relative, "reason":"file_exceeds_size_budget"}, after_journal_fsync)
                        counts["refused"] += 1
                        continue
                    if (snapshot.st_dev, snapshot.st_ino, snapshot.st_size, snapshot.st_mtime_ns) != (after_read.st_dev, after_read.st_ino, after_read.st_size, after_read.st_mtime_ns):
                        raise RuntimeError("source changed while reading snapshot")
                    orig_hash = _sha(original)
                    output_hash = entry["output_sha256"]
                    prepared = prior.get(relative)
                    if orig_hash == output_hash:
                        if prepared and prepared.get("type") == "prepared":
                            _event(journal, {"type":"applied", "path":relative}, after_journal_fsync)
                            counts["applied"] += 1
                        else:
                            counts["unchanged"] += 1
                        continue
                    prepared = prior.get(relative)
                    if prepared and prepared.get("type") == "prepared":
                        if orig_hash == output_hash:
                            _event(journal, {"type":"applied", "path":relative}, after_journal_fsync)
                            counts["applied"] += 1
                            continue
                        if orig_hash != prepared["original_sha256"]:
                            _event(journal, {"type":"refused", "path":relative, "reason":"external_modification"}, after_journal_fsync)
                            counts["refused"] += 1
                            continue
                    elif orig_hash != entry.get("sha256"):
                        _event(journal, {"type":"refused", "path":relative, "reason":"source_hash_mismatch"}, after_journal_fsync)
                        counts["refused"] += 1
                        continue
                    staged = job / entry["staged_path"]
                    try:
                        if staged.stat().st_size > max_file_size:
                            raise ValueError("staged_output_corrupt")
                        output = staged.read_bytes()
                    except OSError:
                        output = b""
                        _event(journal, {"type":"failed", "path":relative, "reason":"staged_output_corrupt"}, after_journal_fsync)
                        counts["failed"] += 1
                        continue
                    if len(output) > max_file_size or _sha(output) != output_hash:
                        _event(journal, {"type":"failed", "path":relative, "reason":"staged_output_corrupt"}, after_journal_fsync)
                        counts["failed"] += 1
                        continue
                    backup_dir = job / "originals"
                    backup_dir.mkdir(exist_ok=True)
                    backup = backup_dir / (hashlib.sha256(relative.encode()).hexdigest() + ".bak")
                    if not backup.exists():
                        backup.write_bytes(original)
                        with backup.open("rb") as stream:
                            os.fsync(stream.fileno())
                    _event(journal, {"type":"prepared", "path":relative, "original_sha256":orig_hash,
                                     "output_sha256":output_hash, "backup":backup.relative_to(job).as_posix(),
                                     "mode":stat.S_IMODE(snapshot.st_mode)}, after_journal_fsync)
                    staged = job / entry["staged_path"]
                    output = staged.read_bytes()
                    if _sha(output) != output_hash:
                        _event(journal, {"type":"failed", "path":relative, "reason":"staged_output_corrupt"}, after_journal_fsync)
                        counts["failed"] += 1
                        continue
                    if before_replace:
                        before_replace(relative)
                    fd, temp = tempfile.mkstemp(dir=source.parent, prefix=f".{source.name}.")
                    try:
                        with os.fdopen(fd, "wb") as stream:
                            stream.write(output); stream.flush(); os.fsync(stream.fileno())
                        os.chmod(temp, entry.get("mode", source.stat().st_mode & 0o777))
                        current = os.lstat(source)
                        if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != (snapshot.st_dev, snapshot.st_ino, snapshot.st_size, snapshot.st_mtime_ns):
                            raise RuntimeError("source changed before replace")
                        os.replace(temp, source)
                    finally:
                        if os.path.exists(temp): os.unlink(temp)
                    if after_replace:
                        after_replace(relative)
                    _event(journal, {"type":"applied", "path":relative}, after_journal_fsync)
                    counts["applied"] += 1
            except FileLockedError as exc:
                _event(journal, {"type":"refused", "path":relative, "reason":str(exc)}, after_journal_fsync)
                counts["refused"] += 1
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                _event(journal, {"type":"failed", "path":relative, "reason":str(exc)}, after_journal_fsync)
                counts["failed"] += 1
        return {key: counts[key] for key in ("applied", "unchanged", "refused", "failed", "cancelled")}
    finally:
        import fcntl
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def apply_batch(*args, **kwargs):
    return run_batch(*args, **kwargs)
