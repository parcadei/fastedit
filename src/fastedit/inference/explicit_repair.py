"""Conservative single-line repair for a declared function signature.

This helper is deliberately standalone: callers must explicitly request the
repair and separately decide whether its result is appropriate to use.
"""

from __future__ import annotations

import re

from ..data_gen.ast_analyzer import parse_diagnostics
from ..split_join import split_lines_keepends
from .ast_utils import get_ast_map_from_source
from .markers import is_marker_line

_IDENTIFIER_TOKENS = re.compile(r"[^\W\d]\w*|\d+", re.UNICODE)


def _without_directives(source: str) -> str:
    """Remove marker directive lines only when outside quoted strings."""
    from ..split_join import mask_string_spans

    lines = split_lines_keepends(source)
    masked = split_lines_keepends(mask_string_spans(source))
    if len(lines) != len(masked):
        return source
    return "".join(
        "" if is_marker_line(masked_line) else line
        for line, masked_line in zip(lines, masked, strict=True)
    )


def _line_body(lines: list[str], index: int) -> list[str]:
    return [line.rstrip("\r\n") for line in lines[index + 1:] if line.strip()][:2]


def declared_signature_repair(
    original: str, snippet: str, target: str, language: str,
) -> str | None:
    """Return a proven one-line signature repair, otherwise ``None``.

    Requires one uniquely named AST definition in the snippet, an original
    syntax error, a single punctuation/whitespace-only corresponding line,
    and the same next two nonblank body lines. Only that original line is
    replaced; every other source byte is retained.
    """
    snippet = _without_directives(snippet)
    original_lines = split_lines_keepends(original)
    snippet_lines = split_lines_keepends(snippet)
    try:
        definitions = [
            node for node in get_ast_map_from_source(snippet, "<snippet>", language)
            if node.name == target
        ]
        if len(definitions) != 1:
            return None
        definition = definitions[0]
        line_index = definition.line_start - 1
        if line_index < 0 or line_index >= len(snippet_lines):
            return None
        declared_raw = snippet_lines[line_index]
        declared = declared_raw.rstrip("\r\n")
        # Confirm the requested bare name appears in this declaration line.
        if target not in _IDENTIFIER_TOKENS.findall(declared):
            return None
        indent = declared[:len(declared) - len(declared.lstrip())]
        if len(_line_body(snippet_lines, line_index)) < 2:
            return None
        if parse_diagnostics(original, language).is_valid:
            return None
        candidates: list[int] = []
        for i, raw in enumerate(original_lines):
            old = raw.rstrip("\r\n")
            old_indent = old[:len(old) - len(old.lstrip())]
            if old_indent != indent:
                continue
            if _IDENTIFIER_TOKENS.findall(old) != _IDENTIFIER_TOKENS.findall(declared):
                continue
            if _line_body(original_lines, i) != _line_body(snippet_lines, line_index):
                continue
            candidates.append(i)
        if len(candidates) != 1:
            return None
        old_raw = original_lines[candidates[0]]
        old = old_raw.rstrip("\r\n")
        if old == declared:
            return None
        # Enforce punctuation/whitespace-only difference by token sequence.
        if _IDENTIFIER_TOKENS.findall(old) != _IDENTIFIER_TOKENS.findall(declared):
            return None
        ending = old_raw[len(old):]
        updated = list(original_lines)
        updated[candidates[0]] = declared + ending
        candidate = "".join(updated)
        before = parse_diagnostics(original, language)
        after = parse_diagnostics(candidate, language)
        if len(before.errors) <= len(after.errors):
            return None
        # The sole line change is guaranteed by construction; require no new
        # diagnostic kinds, allowing errors whose locations shifted due to line length.
        before_kinds = [error[2] for error in before.errors]
        after_kinds = [error[2] for error in after.errors]
        remaining = list(before_kinds)
        for kind in after_kinds:
            if kind not in remaining:
                return None
            remaining.remove(kind)
        return candidate
    except Exception:  # noqa: BLE001 — fail closed when best-effort parsing/resolution fails.
        # Parsing/resolution is evidence, not a reason to disrupt a caller.
        return None
