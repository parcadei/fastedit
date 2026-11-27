"""Pure rename logic: word-boundary symbol rename with tree-sitter skip zones.

Extracted from mcp/tools_ast.py so both the MCP server and CLI can use it
without any MCP dependency.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

from ..split_join import split_lines_keepends

# Tree-sitter node types that represent literal text (not code).
# Matches in these ranges are skipped during rename to avoid
# renaming inside strings, comments, and docstrings.
_SKIP_NODE_TYPES = frozenset({
    # Comments (all languages)
    "comment", "line_comment", "block_comment",
    # String content (language-specific names for the text inside quotes)
    "string_content",                       # Python, Ruby, Rust
    "string_fragment",                      # JavaScript, TypeScript, Java
    "interpreted_string_literal_content",   # Go
})


def _collect_skip_ranges(
    node, ranges: list[tuple[int, int]],
) -> None:
    """Walk tree-sitter AST and collect byte ranges of strings/comments."""
    if node.type in _SKIP_NODE_TYPES:
        ranges.append((node.start_byte, node.end_byte))
        return  # Don't recurse into children (they're covered)
    for child in node.children:
        _collect_skip_ranges(child, ranges)


def _in_skip_zone(
    start: int, end: int, ranges: list[tuple[int, int]],
) -> bool:
    """Check if a byte range overlaps any skip zone."""
    for zone_start, zone_end in ranges:
        if start >= zone_start and end <= zone_end:
            return True
    return False


def do_rename(
    original: str,
    old_name: str,
    new_name: str,
    language: str | None = None,
) -> tuple[str, int, int]:
    """Rename all word-boundary occurrences of old_name to new_name.

    Uses tree-sitter to skip matches inside strings, comments, and docstrings.
    Falls back to plain regex if the language is not supported.

    Args:
        original: The original file content.
        old_name: The symbol name to find.
        new_name: The replacement name.
        language: Optional language identifier for tree-sitter parsing.

    Returns:
        (renamed_text, replacement_count, skipped_count)
    """
    pattern = re.compile(r"\b" + re.escape(old_name) + r"\b")

    # Build skip zones from tree-sitter (strings, comments, docstrings)
    skip_ranges: list[tuple[int, int]] = []
    if language:
        # Deliberate: any tree-sitter failure falls back to unfiltered regex.
        with contextlib.suppress(Exception):
            from ..data_gen.ast_analyzer import parse_code
            tree = parse_code(original, language)
            _collect_skip_ranges(tree.root_node, skip_ranges)

    # Replace only matches outside skip zones
    original_bytes = original.encode("utf-8")
    parts: list[bytes] = []
    last_end = 0
    count = 0

    for m in pattern.finditer(original):
        # Convert char offsets to byte offsets for tree-sitter comparison
        byte_start = len(original[:m.start()].encode("utf-8"))
        byte_end = len(original[:m.end()].encode("utf-8"))

        if _in_skip_zone(byte_start, byte_end, skip_ranges):
            continue

        parts.append(original_bytes[last_end:byte_start])
        parts.append(new_name.encode("utf-8"))
        last_end = byte_end
        count += 1

    parts.append(original_bytes[last_end:])
    renamed = b"".join(parts).decode("utf-8")

    skipped = len(list(pattern.finditer(original))) - count
    return renamed, count, skipped

# ---------------------------------------------------------------------------
# Cross-file rename
# ---------------------------------------------------------------------------

# Default directory names to skip when walking. Rename passes that walk into
# vendor trees are almost always a bug, and the performance cost of re-renaming
# a million vendored files is real, so we prune aggressively. Users who need
# to rename inside these can point rename-all directly at the subdirectory.
DEFAULT_IGNORE_DIRS = frozenset({
    ".git", ".hg", ".svn", ".jj",
    "node_modules", ".npm", "bower_components", ".yarn",
    "__pycache__", ".venv", "venv", "env", ".env",
    ".mypy_cache", ".pytest_cache", ".tox", ".ruff_cache", ".hypothesis",
    "target", ".cargo",
    "build", "dist", "out", ".next", ".nuxt", ".output",
    "vendor", "Godeps",
    ".gradle", ".idea", ".vscode",
    "coverage", ".coverage", "htmlcov",
})

# Valid values for kind_filter. These map to tldr's `definition.kind` field
# for the symbol being renamed. When set, the rename only applies if the
# resolved definition matches — catches same-name collisions like a class
# Foo vs a local variable foo.
_VALID_KIND_FILTERS = frozenset({"class", "function", "method", "variable"})

# tldr `references` output labels each hit with a `kind` and a
# `confidence` (0..1). On its 4 AST-native langs (python, typescript, go,
# rust) tldr emits semantic kinds like "call" / "import" / "read". On the
# other 9 langs it emits `kind="other"` with confidence=1.0 for real code
# hits and confidence=0.5 for string/comment substring hits.
#
# We drive the filter off confidence, not kind, so non-native langs get
# real rename coverage. The `--min-confidence 0.9` CLI flag we pass to
# tldr already excludes the 0.5 "other" substring hits; this client-side
# check is belt-and-suspenders in case a tldr version skew changes the
# scoring. Anything the CLI flag lets through, we apply.
_MIN_REFERENCE_CONFIDENCE = 0.9


class RenameAnalysisError(ValueError):
    """Raised when strict rename analysis cannot establish complete references."""


def _ref_passes_filter(ref: dict) -> bool:
    """Return True iff a tldr reference should participate in a rename.

    Confidence-based: accept any ref whose confidence meets
    :data:`_MIN_REFERENCE_CONFIDENCE`. Missing confidence defaults to 1.0
    (older tldr versions didn't emit the field; the ``--min-confidence``
    CLI flag already gated those anyway). A final safety net in
    :func:`_apply_refs_to_content` verifies the pre-slice matches
    ``old_name`` exactly before any rewrite happens.
    """
    conf = ref.get("confidence")
    if conf is None:
        return True
    try:
        return float(conf) >= _MIN_REFERENCE_CONFIDENCE
    except (TypeError, ValueError):
        return True


def _iter_code_files(
    root: Path,
    supported_exts: set[str],
    ignore_dirs: set[str],
):
    """Yield Path objects for files under root whose suffix is in supported_exts.

    Prunes ignore_dirs at every directory level without descending into them.
    Also prunes any directory containing a Python venv marker (pyvenv.cfg),
    which catches non-standard venv names like .venv311, myenv, virtualenv
    that aren't in DEFAULT_IGNORE_DIRS. Uses os.walk so we can mutate
    dirnames in place (Path.rglob does not). followlinks is False so
    symlinks aren't descended — prevents double-rename when a project has
    a symlink pointing back into its own tree.
    """
    import os
    from pathlib import Path

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        # Prune by basename and by PEP 405 venv marker.
        dirnames[:] = [
            d for d in dirnames
            if d not in ignore_dirs and not (dp / d / "pyvenv.cfg").exists()
        ]
        for name in filenames:
            if Path(name).suffix.lower() in supported_exts:
                yield dp / name


def _extract_json_object(text: str) -> str:
    """Return the first balanced {...} object in text, or '' if none.

    tldr's references command can print trailing 'No references found.' /
    'Suggestions:' lines after the JSON on stdout when there are zero hits.
    We want just the first top-level JSON object.
    """
    start = text.find("{")
    if start == -1:
        return ""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return ""


def _run_tldr_references(
    old_name: str, root: Path, scope: str = "workspace", strict: bool = False,
) -> dict:
    """Invoke `tldr references` and return the parsed JSON payload.

    Args:
        old_name: Symbol to look up.
        root: Path to pass to tldr (directory for scope='workspace',
            single file for scope='file').
        scope: tldr's --scope flag. 'workspace' for cross-file rename,
            'file' for single-file rename.

    Returns an empty payload ({"references": []}) on any failure -- tldr
    missing, timeout, non-zero exit, or unparseable output. The rename then
    becomes a no-op rather than crashing the caller.
    """
    import contextlib
    import json
    import os
    import re
    import subprocess
    import tempfile
    from pathlib import Path as _Path

    from ..io_utils import write_all

    # tldr counts rows by scanning for "\n" -- a bare CR (classic-Mac line
    # ending) is invisible to it and collapses a single-file lookup's rows
    # into one, corrupting the line/column it reports. Point it at an
    # LF-normalized temp copy for the file-scope case (same-length,
    # same-position substitution, so the reported positions stay valid
    # against the real file). Workspace-scope (a whole directory) is left
    # as-is -- normalizing an entire tree is out of scope here.
    query_root = root
    tmp_path = None
    if scope == "file":
        try:
            raw = _Path(root).read_bytes()
            if re.search(rb"\r(?!\n)", raw):
                normalized = re.sub(rb"\r(?!\n)", b"\n", raw)
                fd, tmp_path = tempfile.mkstemp(suffix=_Path(root).suffix)
                write_all(fd, normalized)
                os.close(fd)
                query_root = _Path(tmp_path)
        except OSError:
            pass

    cmd = [
        "tldr", "references", old_name, str(query_root),
        "--format", "json",
        "--scope", scope,
        "--min-confidence", "0.9",
        "--limit", "10000",
    ]
    try:
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60, check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            if strict:
                raise RenameAnalysisError(
                    f"tldr references failed ({exc}); install tldr and retry"
                ) from exc
            return {"references": []}

        if result.returncode != 0:
            message = (result.stderr or "").strip() or f"exit status {result.returncode}"
            if strict:
                raise RenameAnalysisError(f"tldr references failed: {message}")
            return {"references": []}

        payload = _extract_json_object(result.stdout or "")
        if not payload:
            if strict:
                raise RenameAnalysisError("tldr references returned no valid JSON object")
            return {"references": []}
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, ValueError) as exc:
            if strict:
                raise RenameAnalysisError(f"tldr references returned malformed JSON: {exc}") from exc
            return {"references": []}
        if not isinstance(data, dict):
            if strict:
                raise RenameAnalysisError("tldr references JSON must be an object")
            return {"references": []}
        refs = data.get("references", [])
        if not isinstance(refs, list) or any(not isinstance(ref, dict) for ref in refs):
            if strict:
                raise RenameAnalysisError("tldr references field must be a list of objects")
            return {"references": []}
        truncated = data.get("truncated") is True or data.get("has_more") is True
        if strict and (truncated or len(refs) >= 10000):
            raise RenameAnalysisError(
                "tldr references may be truncated at the 10000-reference limit; "
                "narrow the rename scope before retrying"
            )
        data["references"] = refs
        return data
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def _tldr_col_to_byte_offset(line_bytes: bytes, col_1_indexed: int) -> int:
    """Convert tldr's 1-indexed column to a 0-indexed byte offset within the
    given line bytes.

    Empirically, tldr emits *byte* columns (1-indexed), not character columns
    — this was confirmed by observing that a multi-byte UTF-8 character
    earlier in a line shifts the reported column by the extra byte count
    (e.g. `x = "ω"; f = oldFunc()` reports column 15 for `o`, matching its
    byte index 14+1, not its char index 13+1). Likewise, a BOM on line 1
    shifts the first real symbol by 3 columns because the BOM is 3 bytes.

    This helper therefore returns ``col - 1`` directly (clamped to line
    length). Keeping the translator named and central means if tldr ever
    changes semantics we only have one place to fix.
    """
    if col_1_indexed <= 1:
        return 0
    return min(col_1_indexed - 1, len(line_bytes))


def _apply_refs_to_content(
    content: str, refs: list[dict], old_name: str, new_name: str,
) -> tuple[str, int]:
    """Apply a list of tldr reference hits to file content.

    Each ref is {line: int (1-indexed), column: int (1-indexed),
                 end_column: int, kind: str}. We rewrite right-to-left per
    line so earlier edits don't shift later column positions.

    Returns (new_content, replacement_count).
    """
    if not refs:
        return content, 0

    # Split preserving line endings. split_lines_keepends round-trips and counts
    # lines like tldr references do (LF/CR/CRLF only, issue 36).
    lines = split_lines_keepends(content)
    # Dedupe refs by (line, column) — tldr sometimes emits both a
    # 'definition' and a usage-kind row at the same position.
    seen: set[tuple[int, int]] = set()
    unique: list[dict] = []
    for r in refs:
        key = (r.get("line", 0), r.get("column", 0))
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)

    # Bucket refs per line index (0-indexed).
    per_line: dict[int, list[dict]] = {}
    for r in unique:
        line_no = r.get("line", 0)
        if line_no < 1 or line_no > len(lines):
            continue
        per_line.setdefault(line_no - 1, []).append(r)

    count = 0
    old_bytes = old_name.encode("utf-8")
    new_bytes = new_name.encode("utf-8")

    for idx, line_refs in per_line.items():
        raw = lines[idx].encode("utf-8")
        # Sort by column descending so replacements don't invalidate earlier
        # column offsets.
        line_refs.sort(key=lambda r: r.get("column", 0), reverse=True)
        for ref in line_refs:
            col = ref.get("column", 0)
            end_col = ref.get("end_column", col + len(old_name))
            byte_start = _tldr_col_to_byte_offset(raw, col)
            byte_end = _tldr_col_to_byte_offset(raw, end_col)
            # Verify the slice we're about to replace actually equals
            # old_name. Guards against column-math surprises on exotic
            # unicode or tldr version skew.
            if raw[byte_start:byte_end] != old_bytes:
                continue
            raw = raw[:byte_start] + new_bytes + raw[byte_end:]
            count += 1
        lines[idx] = raw.decode("utf-8")

    return "".join(lines), count


def do_cross_file_rename(
    root_dir,
    old_name: str,
    new_name: str,
    supported_exts: set[str] | None = None,
    ignore_dirs: set[str] | None = None,
    kind_filter: str | None = None,
    strict_references: bool = False,
) -> dict:
    """Rename old_name -> new_name across all supported code files under root_dir.

    Drives edits from tldr references <old_name> <root> --format json, which
    uses tree-sitter + language-aware name resolution to distinguish real
    references from coincidental substrings in strings, comments, and
    docstrings. The previous text-based word-boundary engine is no longer the
    primary match source -- it used regex plus a tree-sitter skip-zone filter
    and could not tell a variable foo from a class Foo at the same name.

    Does NOT write any files -- returns a plan that callers can apply
    atomically or preview (dry-run).

    Args:
        root_dir: Path (or str) to walk.
        old_name: Symbol name to find.
        new_name: Replacement name.
        supported_exts: File suffixes to consider (.py/.ts/...). Defaults to
            fastedit's EXTENSION_TO_LANGUAGE keys.
        ignore_dirs: Directory basenames to skip. Defaults to
            DEFAULT_IGNORE_DIRS.
        kind_filter: When set, restrict the rename to targets whose
            tldr-resolved definition.kind matches. Valid values:
            class, function, method, variable. Semantics: this
            filters on the definition's kind (not per-reference usage kind)
            because tldr groups all refs under one resolved definition. An
            unmatched filter returns an empty plan -- the caller can retry
            without the filter or pick a different kind.

    Returns:
        Dict mapping Path -> (new_content, replacement_count, skipped_count,
        read_stat) for every file where replacement_count > 0. read_stat is
        the os.stat_result captured when this file's bytes were read (B37
        lost-update guard): callers that apply the plan through
        ``_atomic_write(expected_stat=read_stat)`` refuse — instead of
        clobbering — when a non-fastedit writer changed the file between
        planning and writing. Files with zero matches are omitted. Binary /
        unreadable files are silently skipped. An empty dict is returned
        when old_name == new_name (no-op guard), when tldr is unavailable,
        or when kind_filter does not match.
    """
    from pathlib import Path

    from ..data_gen.ast_analyzer import EXTENSION_TO_LANGUAGE

    if old_name == new_name:
        return {}

    if kind_filter is not None and kind_filter not in _VALID_KIND_FILTERS:
        raise ValueError(
            f"kind_filter must be one of {sorted(_VALID_KIND_FILTERS)} "
            f"or None, got {kind_filter!r}"
        )

    root = Path(root_dir)
    exts = supported_exts if supported_exts is not None else set(EXTENSION_TO_LANGUAGE.keys())
    ignore = ignore_dirs if ignore_dirs is not None else DEFAULT_IGNORE_DIRS

    # Walk once, keeping both a resolved->original map (so we can return the
    # caller-facing Path as the dict key, not the realpath -- tmp_path on
    # macOS contains a /private prefix after resolve()) and an allowed set.
    # The intersection with tldr's output enforces fastedit's pruning rules
    # (pyvenv.cfg marker, symlink non-following, supported_exts filter) which
    # are stricter than tldr's built-in ignore list.
    resolved_to_original: dict[Path, Path] = {}
    try:
        for p in _iter_code_files(root, exts, ignore):
            try:
                resolved_to_original[p.resolve()] = p
            except OSError:
                resolved_to_original[p] = p
    except OSError:
        pass

    data = _run_tldr_references(old_name, root, strict=strict_references)

    # kind_filter applies to the definition's kind. When the filter does not
    # match the resolved definition, we return {} rather than silently
    # dropping refs -- avoids accidentally renaming a same-name variable
    # when the caller asked for a class-only rename.
    if kind_filter is not None:
        definition = data.get("definition") or {}
        if definition.get("kind") != kind_filter:
            return {}

    # Group refs by resolved path. Filter on confidence rather than kind so
    # non-AST-native langs (java/kotlin/ruby/swift/php/c#/cpp/c/scala/
    # elixir/lua) still get real coverage -- they receive kind="other" with
    # confidence=1.0 for real code hits and 0.5 for string substrings.
    refs_by_file: dict[Path, list[dict]] = {}
    for ref in data.get("references") or []:
        if not _ref_passes_filter(ref):
            continue
        file_str = ref.get("file")
        if not file_str:
            continue
        try:
            resolved = Path(file_str).resolve()
        except (OSError, ValueError):
            continue
        if resolved not in resolved_to_original:
            continue
        refs_by_file.setdefault(resolved, []).append(ref)

    import os

    word_pattern = re.compile(r"\b" + re.escape(old_name) + r"\b")
    plan: dict = {}
    for resolved, refs in refs_by_file.items():
        original_path = resolved_to_original[resolved]
        try:
            original = original_path.read_bytes().decode("utf-8")
            # B37: capture the read-time stat alongside the bytes so callers
            # that apply the plan through _atomic_write(expected_stat=...)
            # can refuse a non-fastedit change that lands in the plan-to-
            # write window. Captured after the read: a write landing between
            # the two makes the write-time stat differ, which is exactly the
            # refusal the guard exists for. A file that vanishes here is
            # skipped like any other unreadable file.
            read_stat = os.stat(original_path)
        except (OSError, UnicodeDecodeError):
            continue
        new_content, count = _apply_refs_to_content(
            original, refs, old_name, new_name,
        )
        if count == 0:
            continue
        # 'skipped' is the number of raw word-boundary occurrences that tldr
        # did *not* verify as a reference -- i.e. hits that live inside
        # strings, comments, or docstrings. Computed client-side because
        # tldr's output does not carry a per-file skip count.
        raw_hits = len(word_pattern.findall(original))
        skipped = max(0, raw_hits - count)
        plan[original_path] = (new_content, count, skipped, read_stat)
    return plan


def do_rename_ast(
    file_path,
    old_name: str,
    new_name: str,
) -> tuple[str, int, int]:
    """Rename all AST-verified references to old_name in a single file.

    Drives matching through tldr references <name> <file> --scope file,
    which uses tree-sitter + language-aware name resolution to distinguish
    real code references from coincidental substrings in strings, comments,
    and docstrings. This replaces the previous regex + tree-sitter skip-zone
    engine (do_rename) for the single-file code path.

    Behaviour when tldr is unavailable or emits no references: returns the
    original content unchanged with count=0 and skipped=0. Callers treat
    count==0 as "no matches" and surface it to the user.

    Args:
        file_path: Path (or str) to a single file.
        old_name: Symbol name to find.
        new_name: Replacement name.

    Returns:
        (new_content, replacement_count, skipped_count).

        skipped_count is the number of raw word-boundary occurrences that
        tldr did *not* verify as a real reference (i.e., substrings inside
        strings, comments, or docstrings). Computed client-side because
        tldr references does not carry a per-file skip count.
    """
    from pathlib import Path

    path = Path(file_path)

    if old_name == new_name:
        try:
            original = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            return "", 0, 0
        return original, 0, 0

    try:
        original = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return "", 0, 0

    data = _run_tldr_references(old_name, path, scope="file")

    # With --scope file, every reference in the payload belongs to `path`.
    # Filter on confidence (see _ref_passes_filter) so non-AST-native langs
    # (kind="other" at confidence 1.0) participate normally; string/comment
    # substring hits (confidence 0.5) are already excluded by the tldr CLI
    # flag plus this belt-and-suspenders client check.
    refs: list[dict] = []
    for ref in data.get("references") or []:
        if not _ref_passes_filter(ref):
            continue
        refs.append(ref)

    new_content, count = _apply_refs_to_content(
        original, refs, old_name, new_name,
    )

    # skipped = raw word-boundary hits not verified as references. Mirrors
    # the semantics exposed by do_cross_file_rename so callers get a
    # consistent "N matches in strings/comments were skipped" signal.
    word_pattern = re.compile(r"\b" + re.escape(old_name) + r"\b")
    raw_hits = len(word_pattern.findall(original))
    skipped = max(0, raw_hits - count)

    return new_content, count, skipped
