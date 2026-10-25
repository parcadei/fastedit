from __future__ import annotations

import re

from ..split_join import mask_string_spans


def normalize_boundary_payload(payload: str, context: str, operation: str, placement: str, language: str | None = None) -> str:
    """Normalize only added payload lines; source/context bytes are never rewritten.

    Trailing horizontal whitespace inside detected string literals is semantic and
    retained. The scanner is intentionally conservative and language-agnostic.
    """
    if operation not in {"append", "prepend"}:
        raise ValueError("operation must be append or prepend")
    if not payload:
        return payload
    # Preserve a payload's line-ending convention while applying line-oriented edits.
    canonical = payload.replace("\r\n", "\n").replace("\r", "\n")
    lines = canonical.split("\n")
    mask = mask_string_spans(canonical)
    starts = [0]
    starts.extend(i + 1 for i, ch in enumerate(canonical) if ch == "\n")
    for index, line in enumerate(lines):
        if not line:
            continue
        start = starts[index]
        # Strip trailing spaces/tabs only when the entire suffix is outside strings.
        cut = len(line)
        while cut and line[cut - 1] in " \t" and mask[start + cut - 1] != "\x00":
            cut -= 1
        lines[index] = line[:cut]

    indent = ""
    # Markdown list continuation inherits the indentation of the last declarative bullet.
    if operation == "append" and (language == "markdown" or language == ".md"):
        bullets = re.findall(r"(?m)^([ \t]*)(?:[-+*]|\d+[.)])[ \t]+", context)
        if bullets:
            indent = bullets[-1]
    if indent:
        # Add inherited list indentation only to nonblank payload lines without explicit indent.
        lines = [indent + line if line and not line.startswith((" ", "\t")) else line for line in lines]
    return "\n".join(lines)
