"""Conservative, dry-run symbol rename adapter for batch refactors."""
from __future__ import annotations

import ast
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from .inference.ast_utils import _resolve_symbol, get_ast_map_from_source
from .inference.rename import do_cross_file_rename


class BatchRenameError(ValueError):
    """A requested rename cannot be proven safe."""


@dataclass(frozen=True)
class RenameEntry:
    path: str
    old_digest: str
    new_bytes: bytes
    count: int
    read_stat: os.stat_result


def _python_ast_definitions(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise BatchRenameError(f"cannot prove rename safety: Python parse failed: {exc}") from exc
    return [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def plan_symbol_rename(root, definition_file, qualified_symbol, new_name):
    """Return a dry-run rename plan; never writes files.

    Because the existing cross-file engine is name-based, this adapter refuses
    any repository with another same-bare-name definition or uncertain Python
    binding evidence instead of representing its output as semantically precise.
    """
    root = Path(root).resolve(strict=True)
    target = Path(definition_file)
    if not target.is_absolute():
        target = root / target
    # Resolve parent while rejecting symlinks at the target itself.
    if target.is_symlink() or not target.is_file():
        raise BatchRenameError("definition_file must be a regular, non-symlink file")
    target = target.resolve(strict=True)
    if not target.is_relative_to(root):
        raise BatchRenameError("definition_file must be within root")
    if not isinstance(new_name, str) or not new_name.isidentifier() or __import__('keyword').iskeyword(new_name):
        raise BatchRenameError(f"invalid identifier: {new_name!r}")
    try:
        original = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise BatchRenameError(f"cannot read definition file: {exc}") from exc
    nodes = get_ast_map_from_source(original, str(target))
    try:
        definition = _resolve_symbol(qualified_symbol, nodes)
    except ValueError as exc:
        raise BatchRenameError(str(exc)) from exc
    if definition is None:
        raise BatchRenameError(f"symbol not found: {qualified_symbol}")
    old_name = definition.name

    # Conservative repository-wide definition census. Python's AST provides
    # definition evidence; any duplicate name is refused, regardless of scope.
    for path in root.rglob("*.py"):
        if any(part in {".git", ".venv", "venv", "__pycache__", "node_modules"} for part in path.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        try:
            names = _python_ast_definitions(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            raise BatchRenameError(f"cannot establish repository definition uniqueness ({path}): {exc}") from exc
        if path != target and old_name in names:
            raise BatchRenameError(f"ambiguous bare name {old_name!r}: another definition in {path}")

    # Name-based matching cannot prove locals/aliases resolve to this symbol;
    # permit only an unaliased import from the exact selected definition module.
    for path in root.rglob("*.py"):
        if any(part in {".git", ".venv", "venv", "__pycache__", "node_modules"} for part in path.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, SyntaxError) as exc:
            raise BatchRenameError(f"cannot prove references in {path}: {exc}") from exc
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if isinstance(node, ast.arg) and node.arg == old_name:
                raise BatchRenameError(f"ambiguous local binding {old_name!r} in {path}")
            if not isinstance(node, ast.alias) or node.name.rsplit(".", 1)[-1] != old_name:
                continue
            if node.asname is not None:
                raise BatchRenameError(f"ambiguous alias binding {old_name!r} in {path}")
            parent = parents.get(node)
            if not isinstance(parent, ast.ImportFrom):
                raise BatchRenameError(f"ambiguous import binding {old_name!r} in {path}")
            module = parent.module
            if not module:
                raise BatchRenameError(f"cannot prove import identity for {old_name!r} in {path}")
            source_path = root.joinpath(*module.split("."))
            candidates = [source_path.with_suffix(".py"), source_path / "__init__.py"]
            resolved = [candidate.resolve() for candidate in candidates if candidate.is_file() and not candidate.is_symlink()]
            if len(resolved) != 1 or resolved[0] != target:
                raise BatchRenameError(f"cannot prove import identity for {old_name!r} in {path}")

    plan = do_cross_file_rename(root, old_name, new_name, strict_references=True)
    entries = []
    for path, (content, count, _skipped, read_stat) in plan.items():
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise BatchRenameError(f"planned path is not a regular in-root file: {path}")
        try:
            current_stat = os.stat(path)
            raw = path.read_bytes()
            if current_stat != read_stat:
                raise BatchRenameError(f"file changed during planning: {path}")
            parsed = get_ast_map_from_source(content, str(path))
            if not parsed:
                raise BatchRenameError(f"renamed file did not parse: {path}")
        except OSError as exc:
            raise BatchRenameError(f"cannot validate planned file {path}: {exc}") from exc
        entries.append(RenameEntry(path.resolve().relative_to(root).as_posix(), hashlib.sha256(raw).hexdigest(), content.encode("utf-8"), count, read_stat))
    return iter(sorted(entries, key=lambda entry: entry.path))
