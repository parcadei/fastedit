from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import stat
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_EXCLUDED_DIRS = {".git", ".venv", "node_modules", "vendor"}
_OPERATIONS: dict[str, set[str]] = {
    "literal_replace": {"kind", "old", "new", "expected_count"},
    "insert_before": {"kind", "anchor", "content", "expected_count"},
    "insert_after": {"kind", "anchor", "content", "expected_count"},
    "delete_block": {"kind", "old", "expected_count"},
    "append": {"kind", "content"},
    "prepend": {"kind", "content"},
    "rename_symbol": {"kind", "definition_file", "symbol", "new_name", "expected_total"},
}


@dataclass(frozen=True)
class JobSpec:
    root: Path
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    operations: tuple[dict[str, Any], ...]

    @property
    def fingerprint(self) -> str:
        data = {"root": str(self.root), "version": 1, "include": self.include,
                "exclude": self.exclude, "operations": self.operations}
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_manifest(source: str | Path | dict[str, Any]) -> JobSpec:
    """Load and strictly validate a version-1 JSON manifest (or decoded object)."""
    if isinstance(source, (str, Path)):
        try:
            with open(source, encoding="utf-8") as stream:
                data = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load manifest: {exc}") from exc
    else:
        data = source
    if not isinstance(data, dict) or set(data) != {"version", "root", "include", "exclude", "operations"}:
        raise ValueError("manifest must contain exactly version, root, include, exclude, operations")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("unsupported manifest version")
    if not isinstance(data["root"], str) or not data["root"]:
        raise ValueError("root must be a non-empty path string")
    root = Path(data["root"]).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("root must be a directory")
    def patterns(key: str) -> tuple[str, ...]:
        value = data[key]
        if not isinstance(value, list) or any(not isinstance(x, str) or not x for x in value):
            raise ValueError(f"{key} must be an array of non-empty strings")
        return tuple(value)
    include, exclude = patterns("include"), patterns("exclude")
    if not include:
        raise ValueError("include must explicitly select files")
    operations = data["operations"]
    if not isinstance(operations, list) or not operations:
        raise ValueError("operations must be a non-empty array")
    normalized: list[dict[str, Any]] = []
    for op in operations:
        if not isinstance(op, dict) or not isinstance(op.get("kind"), str) or op["kind"] not in _OPERATIONS:
            raise ValueError("unknown operation")
        kind = op["kind"]
        if set(op) != _OPERATIONS[kind]:
            raise ValueError(f"invalid fields for {kind}")
        for field in ("old", "anchor"):
            if field in op and (not isinstance(op[field], str) or not op[field]):
                raise ValueError(f"{field} must be a non-empty string")
        for field in ("new", "content"):
            if field in op and not isinstance(op[field], str):
                raise ValueError(f"{field} must be a string")
        if "expected_count" in op and (type(op["expected_count"]) is not int or op["expected_count"] <= 0):
            raise ValueError("expected_count must be a positive integer")
        if kind == "rename_symbol":
            for field in ("symbol", "new_name"):
                if not isinstance(op[field], str) or not op[field]:
                    raise ValueError(f"{field} must be a non-empty string")
            if type(op["expected_total"]) is not int or op["expected_total"] <= 0:
                raise ValueError("expected_total must be a positive integer")
            definition_file = op["definition_file"]
            if not isinstance(definition_file, str) or not definition_file:
                raise ValueError("definition_file must be a non-empty relative path")
            path = Path(definition_file)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("definition_file must be a non-empty relative path without '..'")
        normalized.append(dict(op))
    return JobSpec(root, include, exclude, tuple(normalized))


def _matches(relative: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(relative, p) or Path(relative).match(p) for p in patterns)


def iter_files(job: JobSpec) -> Iterator[Path]:
    """Yield matching regular files without retaining a tree listing; symlinks are skipped."""
    root = job.root.resolve(strict=True)
    pending = [root]
    seen: set[tuple[int, int]] = set()  # prevent hard-link duplicate processing
    try:
        repo = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, shell=False, timeout=30, check=False)
        git_repo = repo.returncode == 0 and Path(repo.stdout.strip()).resolve() == root
    except (OSError, subprocess.TimeoutExpired):
        git_repo = False
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as scan:
                entries = sorted(scan, key=lambda entry: entry.name)
        except OSError:
            continue
        candidates = [e for e in entries if not e.is_symlink() and e.name not in {".", ".."}]
        ignored: set[str] = set()
        if git_repo and candidates:
            proc = subprocess.run(["git", "-C", str(root), "check-ignore", "--stdin", "-z"],
                                  input="".join(os.path.relpath(e.path, root) + "\0" for e in candidates),
                                  text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  shell=False, timeout=30, check=False)
            ignored = set(proc.stdout.split("\0")) - {""}
        directories: list[Path] = []
        for entry in candidates:
            relative = os.path.relpath(entry.path, root).replace(os.sep, "/")
            if relative in ignored:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in _EXCLUDED_DIRS and not _matches(relative, job.exclude):
                        directories.append(Path(entry.path))
                    continue
                info = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or _matches(relative, job.exclude) or not _matches(relative, job.include):
                    continue
                identity = (info.st_dev, info.st_ino)
                if identity in seen:
                    continue
                seen.add(identity)
                with open(entry.path, "rb") as stream:
                    if b"\0" in stream.read(8192):
                        continue
                yield Path(entry.path)
            except OSError:
                continue
        pending.extend(reversed(directories))
