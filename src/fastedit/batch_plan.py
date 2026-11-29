from __future__ import annotations

import difflib
import hashlib
import json
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .batch_manifest import JobSpec, iter_files
from .io_utils import UnsupportedEncodingError, _decode_source_bytes
from .mcp.backup import _fsync_directory
from .split_join import split_lines_keepends

PLAN_NAME = "plan.jsonl"
JOB_NAME = "job.json"
DEFAULT_MAX_FILE_SIZE = 8 * 1024 * 1024


class _PlanWriter:
    def __init__(self, directory: Path, metadata_bytes: bytes, cleanup_stack: ExitStack):
        self.directory = directory
        self.metadata_bytes = metadata_bytes
        self.temp_path = directory / f".{PLAN_NAME}.tmp"
        self.stream = self.temp_path.open("xb")
        self.digest = hashlib.sha256()
        self.count = 0
        self.committed = False
        cleanup_stack.callback(self.abort)

    def write(self, record: dict[str, Any]) -> None:
        line = (json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
        self.stream.write(line)
        self.digest.update(line)
        self.count += 1

    def finish(self) -> Path:
        footer = {"type": "footer", "count": self.count, "plan_sha256": self.digest.hexdigest(),
                  "job_sha256": _sha(self.metadata_bytes)}
        self.stream.write((json.dumps(footer, sort_keys=True, separators=(",", ":")) + "\n").encode())
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        plan = self.directory / PLAN_NAME
        os.replace(self.temp_path, plan)
        _fsync_directory(self.directory)
        self.committed = True
        return plan

    def abort(self) -> None:
        if self.committed:
            return
        if not self.stream.closed:
            self.stream.close()
        self.temp_path.unlink(missing_ok=True)


def _durable_write(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(path.parent)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_source_hash(root: str | Path, entry: dict[str, Any]) -> bool:
    try:
        path = Path(root).resolve(strict=True) / entry["path"]
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            data = stream.read()
            after = os.fstat(stream.fileno())
        return ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
                (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) and _sha(data) == entry["sha256"])
    except (OSError, KeyError, TypeError):
        return False


def _apply(text: str, operation: dict[str, Any]) -> tuple[str, str | None]:
    kind = operation["kind"]
    if kind == "literal_replace":
        count = text.count(operation["old"])
        if count != operation["expected_count"]:
            return text, "expected_count_mismatch"
        return text.replace(operation["old"], operation["new"]), None
    if kind == "delete_block":
        count = text.count(operation["old"])
        if count != operation["expected_count"]:
            return text, "expected_count_mismatch"
        return text.replace(operation["old"], ""), None
    if kind in {"insert_before", "insert_after"}:
        count = text.count(operation["anchor"])
        if count != operation["expected_count"]:
            return text, "expected_count_mismatch"
        anchor = operation["anchor"]
        content = operation["content"]
        if kind == "insert_before":
            return text.replace(anchor, content + anchor), None
        return text.replace(anchor, anchor + content), None
    return text, "unsupported_operation"


def create_plan(job: JobSpec, job_dir: str | Path, max_file_size: int = DEFAULT_MAX_FILE_SIZE,
                preview_bytes: int = 4096, boundary_generator=None) -> Path:
    if len(job.operations) > 1 and any(op["kind"] == "rename_symbol" for op in job.operations):
        raise ValueError("rename_symbol cannot be combined with other operations")
    if len(job.operations) > 1 and any(op["kind"] in ("append", "prepend") for op in job.operations):
        raise ValueError("Boundary operations require a separate reviewed job; mixed operations are not supported")
    with ExitStack() as cleanup_stack:
        return _create_plan_impl(job, job_dir, max_file_size, preview_bytes, boundary_generator,
                                 cleanup_stack=cleanup_stack)


def _create_plan_impl(job: JobSpec, job_dir: str | Path, max_file_size: int = DEFAULT_MAX_FILE_SIZE,
                      preview_bytes: int = 4096, boundary_generator=None, *, cleanup_stack: ExitStack) -> Path:
    directory = Path(job_dir)
    root = job.root.resolve(strict=True)
    rename_ops = [op for op in job.operations if op["kind"] == "rename_symbol"]
    if rename_ops and len(job.operations) != 1:
        raise ValueError("rename_symbol cannot be combined with other operations")
    if rename_ops:
        from .batch_refactor import plan_symbol_rename

        operation = rename_ops[0]
        entries = list(plan_symbol_rename(root, operation["definition_file"], operation["symbol"], operation["new_name"]))
        if sum(entry.count for entry in entries) != operation["expected_total"]:
            raise ValueError("rename_symbol expected_total mismatch")
        selected = {path.relative_to(root).as_posix() for path in iter_files(job)}
        for entry in entries:
            if entry.path not in selected:
                raise ValueError(f"rename_symbol reference is excluded by include/exclude patterns: {entry.path}")
        directory.mkdir(parents=True, exist_ok=False)
        metadata = {"version": 1, "root": str(root), "fingerprint": job.fingerprint}
        metadata_bytes = (json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
        _durable_write(directory / JOB_NAME, metadata_bytes)
        staged_dir = directory / "staged"
        staged_dir.mkdir(exist_ok=True)
        writer = _PlanWriter(directory, metadata_bytes, cleanup_stack)
        for entry in entries:
            source = root / entry.path
            original = source.read_bytes()
            output = entry.new_bytes
            if len(original) > max_file_size:
                raise ValueError(f"file_exceeds_size_budget: {entry.path}")
            if _sha(original) != entry.old_digest:
                raise ValueError(f"source_changed_during_planning: {entry.path}")
            try:
                text, codec = _decode_source_bytes(original, source)
                output_text = output.decode(codec)
            except (UnicodeError, UnsupportedEncodingError) as exc:
                raise ValueError(f"rename output encoding mismatch: {entry.path}") from exc
            staged = staged_dir / (hashlib.sha256(entry.path.encode()).hexdigest() + ".out")
            _durable_write(staged, output)
            writer.write({"path": entry.path, "status": "planned", "refusals": [], "sha256": _sha(original),
                          "size": len(original), "mode": stat.S_IMODE(entry.read_stat.st_mode), "codec": codec,
                          "output_sha256": _sha(output), "staged_path": staged.relative_to(directory).as_posix(),
                          "preview": "".join(difflib.unified_diff(split_lines_keepends(text), split_lines_keepends(output_text), n=3))[:preview_bytes]})
        return writer.finish()
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {"version": 1, "root": str(root), "fingerprint": job.fingerprint}
    metadata_bytes = (json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    _durable_write(directory / JOB_NAME, metadata_bytes)
    if boundary_generator is None:
        # append/prepend are planned hermetically unless a caller injects its own generator,
        # whose bytes the expected-bytes check below still verifies (TRDD-2DHO00TW).
        from .batch_boundary import make_boundary_generator

        boundary_generator = make_boundary_generator()
    writer = _PlanWriter(directory, metadata_bytes, cleanup_stack)
    staged_dir = directory / "staged"
    staged_dir.mkdir(exist_ok=True)
    for source in iter_files(job):
        rel = source.relative_to(root).as_posix()
        record: dict[str, Any] = {"path": rel, "status": "planned", "refusals": []}
        try:
            with source.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("not_regular_file")
                if before.st_size > max_file_size:
                    raise ValueError("file_exceeds_size_budget")
                original = stream.read(max_file_size + 1)
                after = os.fstat(stream.fileno())
            if len(original) > max_file_size:
                raise ValueError("file_exceeds_size_budget")
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError("source_changed_while_reading")
            text, codec = _decode_source_bytes(original, source)
            record.update({"sha256": _sha(original), "size": len(original), "mode": stat.S_IMODE(before.st_mode), "codec": codec})
            output = text
            refusal = None
            for operation in job.operations:
                if operation["kind"] in {"append", "prepend"}:
                    if not callable(boundary_generator):
                        refusal = "boundary_generator_required"
                        break
                    try:
                        candidate = boundary_generator(source, operation["content"], operation["kind"], original)
                        if not isinstance(candidate, bytes):
                            raise TypeError("boundary_generator_must_return_bytes")
                        payload_codec = "utf-8" if codec == "utf-8-sig" else codec
                        from .inference.boundary_normalize import (
                            normalize_boundary_payload,
                        )

                        payload_text = normalize_boundary_payload(
                            operation["content"], text, operation["kind"], "eof" if operation["kind"] == "append" else "bof",
                            {".md": "markdown", ".markdown": "markdown"}.get(source.suffix.lower()),
                        )
                        payload = payload_text.encode(payload_codec)
                        eol = b"\r\n" if b"\r\n" in original else b"\n"
                        normalized = payload.replace(b"\r\n", b"\n").replace(b"\r", b"\n").replace(b"\n", eol)
                        if operation["kind"] == "append":
                            separator = eol if original and not original.endswith((b"\n", b"\r")) else b""
                            expected = original + separator + normalized
                            if original.endswith(b"\n") and not normalized.endswith((b"\n", b"\r")) or not original and not normalized.endswith((b"\n", b"\r")):
                                expected += eol
                        else:
                            expected = normalized + (eol if original else b"") + original
                        if candidate != expected:
                            raise ValueError("boundary_candidate_mismatch")
                        if not validate_source_hash(root, record):
                            raise ValueError("source_changed_during_boundary_generation")
                        from .inference.boundary_edit import _validate_boundary_syntax

                        _validate_boundary_syntax(original, candidate, source, codec)
                        output = candidate.decode(codec)
                    except Exception as exc:  # noqa: BLE001 -- callback/serialization boundary must refuse every generator failure
                        refusal = str(exc) or "boundary_generator_failed"
                        break
                else:
                    output, refusal = _apply(output, operation)
                if refusal:
                    break
            if refusal:
                record.update(status="refused", refusals=[{"reason": refusal}])
            else:
                encoded = output.encode(codec)
                name = hashlib.sha256(rel.encode()).hexdigest() + ".out"
                staged = staged_dir / name
                _durable_write(staged, encoded)
                record.update({"output_sha256": _sha(encoded), "staged_path": staged.relative_to(directory).as_posix(),
                               "preview": "".join(difflib.unified_diff(split_lines_keepends(text), split_lines_keepends(output), n=3))[:preview_bytes]})
        except (OSError, ValueError, UnicodeError, UnsupportedEncodingError) as exc:
            record.update(status="refused", refusals=[{"reason": str(exc) or "unsupported_encoding"}])
        writer.write(record)
    return writer.finish()


def _validate_entry(entry: Any, directory: Path) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise TypeError("plan entry must be an object")
    rel = entry.get("path")
    if not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError
    if entry.get("status") == "planned":
        staged = entry.get("staged_path")
        if not isinstance(staged, str) or Path(staged).is_absolute() or ".." in Path(staged).parts:
            raise ValueError
        target = (directory / staged).resolve(strict=True)
        if not target.is_relative_to(directory.resolve()):
            raise ValueError
        if _sha(target.read_bytes()) != entry.get("output_sha256"):
            raise ValueError
    return entry


def _plan_stat(stream) -> tuple[int, int, int, int]:
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def read_plan(plan_path: str | Path, root: str | Path) -> Iterator[dict[str, Any]]:
    plan = Path(plan_path).resolve(strict=True)
    directory = plan.parent
    try:
        metadata_raw = (directory / JOB_NAME).read_bytes()
        metadata = json.loads(metadata_raw)
        resolved_root = Path(root).resolve(strict=True)
        metadata_root = metadata.get("root")
        if metadata.get("version") != 1 or not isinstance(metadata_root, str):
            raise ValueError
        if Path(metadata_root).resolve(strict=True) != resolved_root:
            raise ValueError
        max_record_bytes = 8 * 1024 * 1024
        with plan.open("rb") as stream:
            before = _plan_stat(stream)
            digest = hashlib.sha256()
            count = 0
            footer = None
            while True:
                line = stream.readline(max_record_bytes + 1)
                if not line:
                    break
                if len(line) > max_record_bytes or not line.endswith(b"\n"):
                    raise ValueError
                record = json.loads(line)
                if isinstance(record, dict) and record.get("type") == "footer":
                    if footer is not None:
                        raise ValueError
                    footer = record
                    if stream.readline(1):
                        raise ValueError
                    break
                digest.update(line)
                count += 1
            if footer is None or footer.get("count") != count or footer.get("plan_sha256") != digest.hexdigest() or footer.get("job_sha256") != _sha(metadata_raw):
                raise ValueError
            if _plan_stat(stream) != before:
                raise ValueError
            stream.seek(0)
            for _ in range(count):
                line = stream.readline(max_record_bytes + 1)
                if len(line) > max_record_bytes or not line.endswith(b"\n"):
                    raise ValueError
                entry = _validate_entry(json.loads(line), directory)
                if _plan_stat(stream) != before:
                    raise ValueError
                yield entry
            if _plan_stat(stream) != before:
                raise ValueError
    except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
        raise ValueError("incomplete or tampered plan") from exc
    except ValueError as exc:
        if str(exc) == "incomplete or tampered plan":
            raise
        raise ValueError("incomplete or tampered plan") from exc


def verify_source(entry: dict[str, Any], root: str | Path) -> bool:
    return validate_source_hash(root, entry)
