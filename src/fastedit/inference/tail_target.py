"""Conservative helper for locating a symbol at a valid file tail."""

from __future__ import annotations

from ..data_gen.ast_analyzer import validate_parse
from ..split_join import split_lines
from .ast_utils import get_ast_map_from_source


def locate_valid_tail(
    original: str,
    snippet: str,
    target: str,
    file_path: str,
    language: str,
    max_chars: int = 200000,
) -> tuple[int, int] | None:
    """Return a parse-valid tail containing only the requested top-level target.

    The snippet's AST provides the target's precise first line; this line is
    used as an exact anchor in the original, avoiding ambiguous signature
    matches (notably decorated definitions).
    """
    snippet_nodes = get_ast_map_from_source(snippet, file_path, language)
    definitions = [node for node in snippet_nodes if node.name == target]
    if len(definitions) != 1:
        return None
    first_line = definitions[0].line_start
    snippet_lines = split_lines(snippet)
    if not 1 <= first_line <= len(snippet_lines):
        return None
    header = snippet_lines[first_line - 1]
    original_lines = split_lines(original)
    matches = [i for i, line in enumerate(original_lines) if line == header]
    if len(matches) != 1:
        return None
    start = matches[0]
    tail = "\n".join(original_lines[start:])
    if len(tail) > max_chars or not validate_parse(tail, language):
        return None
    tail_nodes = get_ast_map_from_source(tail, file_path, language)
    parents = [node for node in tail_nodes if node.parent is None]
    target_nodes = [node for node in parents if node.name == target]
    # Reject siblings after the target rather than silently truncating them.
    if len(target_nodes) != 1 or len(parents) != 1:
        return None
    return (start + 1, len(original_lines))
