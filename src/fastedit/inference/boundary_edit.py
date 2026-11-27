from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

from ..file_lock import acquire_edit_lock
from ..mcp.backup import BackupStore, _atomic_write
from ..resource_hub import acquire_heavy_slot_for_path
from ..split_join import split_lines_keepends
from ..stream_commit import commit_insertion
from .append_plan import BoundaryEditPlan, plan_boundary_file
from .boundary_model import model_worker
from .boundary_normalize import normalize_boundary_payload
from .boundary_transport import protect_existing_whitespace
from .supervised_worker import supervised_call


@dataclass(frozen=True, slots=True)
class BoundaryEditResult:
    path: Path
    inserted: bytes
    lines: int


def _validate_boundary_syntax(original_bytes: bytes, candidate_bytes: bytes, target_path: str | Path, encoding: str) -> None:
    from collections import Counter

    from ..lang_attributes import extract_attributes, format_for_path
    from .boundary_validation import BoundaryValidationError

    path = Path(target_path)
    codec = "utf-8-sig" if encoding == "utf-8-sig" else encoding
    original_text = original_bytes.decode(codec)
    candidate_text = candidate_bytes.decode(codec)
    fmt = format_for_path(path)
    if fmt is not None:
        original_unclosed = Counter(
            (trait.kind, trait.value)
            for trait in extract_attributes(original_text, fmt)
            if trait.kind in {"md_fence_unclosed", "md_frontmatter_unclosed"}
        )
        candidate_unclosed = Counter(
            (trait.kind, trait.value)
            for trait in extract_attributes(candidate_text, fmt)
            if trait.kind in {"md_fence_unclosed", "md_frontmatter_unclosed"}
        )
        if candidate_unclosed - original_unclosed:
            raise BoundaryValidationError(
                f"new unclosed Markdown structure: {candidate_unclosed - original_unclosed}"
            )

    suffix = path.suffix.lower()
    if suffix == ".toml":
        try:
            tomllib.loads(original_text)
        except tomllib.TOMLDecodeError:
            pass
        else:
            try:
                tomllib.loads(candidate_text)
            except tomllib.TOMLDecodeError as exc:
                raise BoundaryValidationError(f"candidate is invalid TOML: {exc}") from exc
    elif suffix == ".json":
        try:
            json.loads(original_text)
        except json.JSONDecodeError:
            pass
        else:
            try:
                json.loads(candidate_text)
            except json.JSONDecodeError as exc:
                raise BoundaryValidationError(f"candidate is invalid JSON: {exc}") from exc
    else:
        from ..data_gen.ast_analyzer import detect_language, parse_code

        language = detect_language(path)
        if language is not None:
            try:
                original_tree = parse_code(original_text, language)
                candidate_tree = parse_code(candidate_text, language)
            except Exception as exc:
                raise ValueError(f"tree-sitter validation unavailable for {language}: {exc}") from exc
            if not original_tree.root_node.has_error and candidate_tree.root_node.has_error:
                raise BoundaryValidationError(f"candidate has a tree-sitter syntax error ({language})")


def _expected_insert(plan: BoundaryEditPlan) -> bytes:
    encoding = "utf-8" if plan.encoding == "utf-8-sig" else plan.encoding
    context_text = plan.input_context.decode(encoding)
    language = "markdown" if plan.source_suffix.lower() in {".md", ".markdown"} else None
    normalized = normalize_boundary_payload(
        plan.requested_payload, context_text, plan.operation, plan.placement_mode, language=language
    )
    payload = normalized.replace("\r\n", "\n").replace("\r", "\n").replace("\n", plan.eol).encode(encoding)
    eol = plan.eol.encode("ascii")
    if plan.placement_mode in {"json-object-member", "json-array-value"}:
        return plan.separator + payload
    if plan.placement_mode in {"json-object", "json-array"}:
        return eol + payload
    if plan.placement_mode == "python-main-guard":
        return payload.rstrip(b"\r\n") + eol * 2
    if plan.operation == "append":
        prefix = b"" if plan.source_size == 0 or plan.final_newline else eol
        wants_final_newline = plan.final_newline or plan.source_size == 0
        if wants_final_newline and payload and not payload.endswith(eol):
            payload += eol
        elif not wants_final_newline and payload.endswith(eol):
            payload = payload[:-len(eol)]
        return prefix + payload
    return payload + (eol if plan.source_size else b"")


def _model_candidate(plan: BoundaryEditPlan, diagnostic: str | None, model_path: str, cache_dir: str,
                     timeout_s: float, max_input_tokens: int, reserve_output_tokens: int) -> bytes:
    context_bytes = plan.input_context
    local_offset = plan.insertion_offset - plan.context_offset
    expected = _expected_insert(plan)
    prefix, suffix, restore_whitespace = protect_existing_whitespace(
        context_bytes[:local_offset], context_bytes[local_offset:], expected
    )
    snippet_bytes = prefix + expected + suffix
    transport_codec = (
        "utf-8-sig" if plan.encoding == "utf-8-sig" and plan.context_offset == 0
        else "utf-8" if plan.encoding == "utf-8-sig"
        else plan.encoding
    )
    context = (prefix + suffix).decode(transport_codec)
    snippet = snippet_bytes.decode(transport_codec)
    request = {
        "original_context": context, "snippet": snippet, "language": None,
        "model_path": model_path, "cache_dir": cache_dir,
        "max_input_tokens": max_input_tokens, "reserve_output_tokens": reserve_output_tokens,
        "max_new_tokens": reserve_output_tokens,
    }
    response = supervised_call(model_worker, request, timeout_s=timeout_s, max_response_bytes=8 * 1024 * 1024)
    merged = response.get("merged_code")
    if not isinstance(merged, str):
        raise TypeError("model worker returned no merged_code")
    if (plan.context_offset + len(context_bytes) == plan.source_size and plan.final_newline
            and not merged.endswith(("\n", "\r"))):
        merged += plan.eol
    encoding = "utf-8" if plan.encoding == "utf-8-sig" else plan.encoding
    encoded = merged.encode(encoding)
    if plan.encoding == "utf-8-sig" and plan.context_offset == 0:
        if merged.startswith("\ufeff"):
            raise ValueError("model response contains an unexpected duplicate BOM")
        encoded = b"\xef\xbb\xbf" + encoded
    return restore_whitespace(encoded)


def refuse_append_inside_open_fence(original: bytes, encoding: str, target_path: str | Path) -> None:
    """Refuse an end-of-file append when the whole file ends inside an unclosed code fence."""
    # Judged on the WHOLE file, never on a bounded tail: a tail window can cut a balanced
    # fence in half and make a healthy file look unclosed (issue 30, R5). The fence rule
    # comes from the format's declared traits (lang_attributes), so a ``` inside a Python
    # string is never mistaken for a Markdown fence.
    from ..lang_attributes import extract_attributes, format_for_path

    fmt = format_for_path(Path(target_path))
    if fmt is None:
        return
    text = original.decode("utf-8" if encoding == "utf-8-sig" else encoding)
    if any(trait.kind == "md_fence_unclosed" for trait in extract_attributes(text, fmt)):
        raise ValueError("file ends inside an unclosed code fence; appended text would land inside it")


def _payload_lines(payload: str) -> int:
    """Lines the caller asked to add; separators and placement padding are not counted."""
    # Counted on the payload itself: the inserted bytes also carry the separator that ends an
    # unterminated last line, a JSON comma, or the blank line before a Python main guard.
    # Issue 36: counted with the shared splitter (CRLF, LF and bare CR end a line; U+2028 and
    # the other separators are content), the same line model every other line-addressed view uses.
    return len(split_lines_keepends(payload))


def edit_boundary(path, payload, operation, placement: str | None = None, after_prologue=False):
    """Insert payload at a supported source boundary, hermetically (no model, zero tokens).

    The candidate is the original bytes with the exact planned insertion spliced in at the
    planned offset. A model only retyped context plus insertion and the result was accepted
    solely when it was byte-identical to this splice, so it could add nothing and failed on
    fences, long payloads and multi-byte text (issues 29, 30, 31).
    """
    target = Path(path)
    if operation not in ("append", "prepend"):
        raise ValueError("operation must be append or prepend")
    if placement is None:
        placement = "eof" if operation == "append" else "bof"
    if placement not in ({"eof", "as-last-member", "json-object", "json-array", "python-main-guard"} if operation == "append" else {"bof"}):
        raise ValueError("Unsupported placement")
    with acquire_heavy_slot_for_path(target), acquire_edit_lock(target):
        plan = plan_boundary_file(target, payload, operation=operation, placement=placement,
                                  context_byte_cap=1024, after_prologue=after_prologue)
        if not plan.accepted:
            raise ValueError(plan.refusal)
        expected = _expected_insert(plan)

        if plan.source_size > 8 * 1024 * 1024:
            if target.suffix.lower() not in {".txt", ".log"}:
                raise ValueError("Boundary edits above 8 MiB are refused until streaming backup integration")
            commit_insertion(target, plan.insertion_offset, expected,
                             expected_digest=plan.source_digest, expected_stat=plan.source_stat)
            return BoundaryEditResult(target, expected, _payload_lines(plan.requested_payload))

        original = target.read_bytes()
        if len(original) != plan.source_size or hashlib.sha256(original).hexdigest() != plan.source_digest:
            raise ValueError("Target changed while planning")
        if operation == "append" and placement == "eof":
            refuse_append_inside_open_fence(original, plan.encoding, target)
        offset = plan.insertion_offset
        candidate = original[:offset] + expected + original[offset:]
        _validate_boundary_syntax(original, candidate, target, plan.encoding)

        encoded = candidate.decode(plan.encoding)
        backups = BackupStore()
        _atomic_write(target, encoded, backups=backups, encoding=plan.encoding,
                      expected_stat=plan.source_stat)
        return BoundaryEditResult(target, expected, _payload_lines(plan.requested_payload))
