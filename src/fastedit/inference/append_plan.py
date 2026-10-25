from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

Operation = Literal["append", "prepend"]

_DEFAULT_END_GUARDS = {
    ".json": lambda text: bool(text.strip()) and text.rstrip().endswith(("}", "]")),
    ".py": lambda text: re.search(
        r"(?m)^[ \t]*if\s+__name__\s*==\s*(['\"])__main__\1\s*:[^\n]*(?:\n|$)(?:(?:[ \t]+[^\n]*(?:\n|$))|(?:[ \t]*\n))*\Z",
        text,
    ) is not None,
}


@dataclass(frozen=True, slots=True)
class BoundaryEditPlan:
    input_context: bytes
    context_offset: int
    source_size: int
    source_digest: str
    requested_payload: str
    operation: Operation
    placement_mode: str
    eol: str
    bom: bool  # Whether the source begins with a UTF-8 BOM, independent of bounded context.
    final_newline: bool
    expected_unchanged_spans: tuple[tuple[int, int], ...]
    encoding: str
    insertion_offset: int
    separator: bytes = b""
    refusal: str | None = None
    source_stat: os.stat_result | None = None

    @property
    def accepted(self) -> bool:
        return self.refusal is None

    @property
    def input_tail(self) -> bytes:
        return self.input_context

    @property
    def tail_offset(self) -> int:
        return self.context_offset

    @property
    def preserved_prefix_boundary(self) -> int:
        return self.context_offset

    @property
    def preserved_prefix_digest(self) -> str:
        # Digest exactly the prefix ending at the advertised boundary.
        return self._prefix_digest

    _prefix_digest: str = ""
    source_suffix: str = ""


AppendPlan = BoundaryEditPlan


class AppendPlanError(ValueError):
    pass


def _digest(stream, size: int) -> str:
    stream.seek(0)
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        block = stream.read(min(65536, remaining))
        if not block:
            raise AppendPlanError("File changed while planning")
        digest.update(block)
        remaining -= len(block)
    return digest.hexdigest()


def _payload(payload: str, limit: int) -> bytes:
    if limit < 0 or len(payload) > limit:
        raise AppendPlanError("Payload exceeds configured limit")
    encoded = payload.encode("utf-8")
    if len(encoded) > limit:
        raise AppendPlanError("Payload exceeds configured byte limit")
    return encoded


def _prologue_end(raw: bytes, encoding: str) -> int:
    """Return byte offset after the source prologue, refusing incomplete headers."""
    if encoding not in ("utf-8", "utf-8-sig"):
        raise AppendPlanError("Cannot safely locate prologue in non-UTF-8 source")
    start = 3 if raw.startswith(b"\xef\xbb\xbf") else 0
    lines = raw[start:].splitlines(keepends=True)
    if not lines:
        return start
    first = lines[0].decode("utf-8")
    if first.startswith("---") and first.rstrip("\r\n") == "---":
        offset = start + len(lines[0])
        for line in lines[1:]:
            offset += len(line)
            if line.rstrip(b"\r\n") in (b"---", b"..."):
                return offset
        raise AppendPlanError("Unterminated frontmatter in bounded context")
    index = 0
    if first.startswith("#!"):
        index = 1
        if len(lines) < 2:
            raise AppendPlanError("Prologue extends beyond bounded context")
    if len(lines) > index and re.match(r"^\s*#.*coding[:=]", lines[index].decode("utf-8")):
        offset = start + (len(lines[0]) if index == 1 else 0)
        if index == 1 and len(lines) < 2:
            raise AppendPlanError("Prologue extends beyond bounded context")
        if index == 0:
            offset += len(lines[0])
        else:
            offset += len(lines[1])
        return offset
    if first.startswith("#!"):
        return start + len(lines[0])
    return start


def _closed_fences(text: str) -> bool:
    opened: tuple[str, int] | None = None
    for line in text.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if match:
            fence = match.group(1)
            if opened is None:
                opened = (fence[0], len(fence))
            elif fence[0] == opened[0] and len(fence) >= opened[1]:
                opened = None
    return opened is None


def _build_plan(
    stream,
    payload: str,
    *,
    operation: Operation,
    placement: str,
    context_byte_cap: int,
    max_payload_bytes: int,
    token_budget: Callable | None,
    max_input_tokens: int | None,
    reserve_output_tokens: int,
    instruction: str,
    after_prologue: bool,
    source_stat: os.stat_result | None,
    source_suffix: str | None = None,
) -> BoundaryEditPlan:
    if context_byte_cap <= 0:
        raise ValueError("context_byte_cap must be positive")
    _payload(payload, max_payload_bytes)
    size = stream.seek(0, os.SEEK_END)
    offset = 0 if operation == "prepend" else max(0, size - context_byte_cap)
    stream.seek(0)
    header = stream.read(min(4, size))
    bom = header.startswith(b"\xef\xbb\xbf")
    if header.startswith(
        (b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00")
    ):
        raise AppendPlanError("Unsupported or invalid bounded source encoding")
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    valid_utf8 = True
    first = True
    stream.seek(0)
    while True:
        block = stream.read(65536)
        if not block:
            break
        digest.update(block)
        if first:
            first = False
            if b"\x00" in block:
                raise AppendPlanError("Unsupported or invalid bounded source encoding")
        if valid_utf8:
            try:
                decoder.decode(block, final=False)
            except UnicodeDecodeError:
                valid_utf8 = False
    try:
        if valid_utf8:
            decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        if bom:
            raise AppendPlanError(
                "Unsupported or invalid bounded source encoding"
            ) from exc
        valid_utf8 = False
    encoding = "utf-8-sig" if bom else "utf-8" if valid_utf8 else "latin-1"
    stream.seek(0)
    prefix_hash = hashlib.sha256()
    remaining = offset
    while remaining:
        block = stream.read(min(65536, remaining))
        if not block:
            raise AppendPlanError("File changed while planning")
        prefix_hash.update(block)
        remaining -= len(block)
    if operation == "append":
        offset = max(0, size - context_byte_cap)
    if operation == "prepend" and bom:
        offset = 3
    stream.seek(offset)
    raw = stream.read(min(context_byte_cap, size - offset))
    if encoding in ("utf-8", "utf-8-sig"):
        if operation == "append" and offset:
            lead = 0
            while lead < len(raw) and raw[lead] & 0xC0 == 0x80:
                lead += 1
            if lead < len(raw):
                raw, offset = raw[lead:], offset + lead
        # Trim incomplete final codepoint from either bounded context.
        if operation == "prepend":
            decoder = codecs.getincrementaldecoder("utf-8")("strict")
            decoder.decode(raw, final=False)
            pending, _ = decoder.getstate()
            if pending:
                raw = raw[: -len(pending)]
        if operation == "append" and offset:
            selected = b"".join(raw.splitlines(keepends=True)[-8:])
            offset += len(raw) - len(selected)
            raw = selected
    stream.seek(0)
    prefix_hash = hashlib.sha256()
    remaining = offset
    while remaining:
        block = stream.read(min(65536, remaining))
        if not block:
            raise AppendPlanError("File changed while planning")
        prefix_hash.update(block)
        remaining -= len(block)
    try:
        text = raw.decode(
            "utf-8-sig"
            if encoding == "utf-8-sig" and offset == 0
            else ("utf-8" if encoding == "utf-8-sig" else encoding)
        )
    except UnicodeError as exc:
        raise AppendPlanError("Unsupported or invalid bounded source encoding") from exc
    if token_budget is not None:
        measured = token_budget(instruction, text, payload)
        if (
            max_input_tokens is not None
            and measured + reserve_output_tokens > max_input_tokens
        ):
            raise AppendPlanError(
                "Rendered prompt plus output reserve exceeds token budget"
            )
    elif max_input_tokens is not None:
        raise ValueError("token_budget callback required when a token limit is set")
    if (
        operation == "prepend"
        and (text.startswith(("\ufeff", "---")) or re.match(r"#!|#.*coding[:=]", text))
        and not after_prologue
    ):
        raise AppendPlanError(
            "Protected prepend prologue requires explicit after_prologue placement"
        )
    if (
        operation == "append"
        and re.search(r"(?m)^\s*(```|~~~)", text)
        and not _closed_fences(text)
    ):
        raise AppendPlanError("Unclosed Markdown fence in bounded context")
    if placement not in (
        "eof",
        "bof",
        "as-last-member",
        "json-object",
        "json-array",
        "python-main-guard",
    ):
        raise AppendPlanError(f"Unsupported placement: {placement}")
    if operation == "append" and placement == "eof" and source_suffix:
        classifier = _DEFAULT_END_GUARDS.get(source_suffix.lower())
        if classifier is not None and classifier(text):
            guidance = "--as-last-member"
            raise AppendPlanError(f"Default append refused: source ends with a protected structural guard; use {guidance}")

    mode = placement
    json_structural = False
    root = None
    insertion = size if operation == "append" else (3 if bom else 0)
    if operation == "prepend" and after_prologue:
        stream.seek(0)
        prologue_source = stream.read(min(context_byte_cap, size))
        insertion = _prologue_end(prologue_source, encoding)
    if placement in ("as-last-member", "json-object", "json-array"):
        json_structural = True
        if size > context_byte_cap or offset:
            raise AppendPlanError(
                "JSON structural placement exceeds context bound; increase context_byte_cap"
            )
        try:
            root = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AppendPlanError("Invalid JSON root") from exc
        if placement == "as-last-member":
            if isinstance(root, list):
                try:
                    json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise AppendPlanError("Invalid JSON array value payload") from exc
                mode = "json-array-value"
            elif not isinstance(root, dict):
                raise AppendPlanError("JSON root must be an object or array")
            else:
                placement = "json-object"
        if placement == "json-array":
            try:
                json.loads(payload)
            except json.JSONDecodeError as exc:
                raise AppendPlanError("Invalid JSON array value payload") from exc
            if not isinstance(root, list):
                raise AppendPlanError("JSON root must be an array")
            mode = "json-array-value"
        elif placement == "json-object":
            try:
                members = json.loads("{" + payload + "}")
            except json.JSONDecodeError as exc:
                raise AppendPlanError(
                    "Object payload must be a valid JSON member"
                ) from exc
            if not isinstance(root, dict) or len(members) != 1:
                raise AppendPlanError("Object payload must be exactly one JSON member")
            key = next(iter(members))
            if key in root:
                raise AppendPlanError("Duplicate JSON object key")
            mode = "json-object-member"
        closer = len(text.rstrip()) - 1
        boundary = closer
        while boundary > 0 and text[boundary - 1].isspace():
            boundary -= 1
        insertion = offset + len(text[:boundary].encode("utf-8" if encoding == "utf-8-sig" else encoding)) + (3 if bom and offset == 0 else 0)
    if placement == "python-main-guard":
        guard = re.search(r"(?m)^[ \t]*if\s+__name__\s*==\s*(['\"])__main__\1\s*:", text)
        if guard is None:
            raise AppendPlanError("No supported Python main guard in bounded context")
        bom_bytes = 3 if bom and offset == 0 else 0
        insertion = offset + bom_bytes + len(text[:guard.start()].encode("utf-8"))
        mode = "python-main-guard"
    final_newline = size > 0 and raw.endswith((b"\n", b"\r"))
    eol = "\r\n" if "\r\n" in text else "\r" if "\r" in text and "\n" not in text else "\n"
    multiline = "\n" in text or "\r" in text
    member_indent = ""
    if json_structural and root and multiline:
        lines = text.splitlines()
        member_indent = next((line[:len(line) - len(line.lstrip(" \t"))] for line in reversed(lines[:-1]) if line.strip()), "  ")
    separator = (
        (b"," + eol.encode() + member_indent.encode() if root and multiline else b", " if root else b"")
        if json_structural
        else ((b"" if size == 0 or final_newline else eol.encode())
              if operation == "append" else (eol.encode() if size else b""))
    )
    return BoundaryEditPlan(
        raw,
        offset,
        size,
        digest.hexdigest(),
        payload,
        operation,
        mode,
        eol,
        bom,
        final_newline,
        ((0, size),) if operation == "append" else ((0, insertion), (insertion, size)),
        encoding,
        insertion,
        separator,
        source_stat=source_stat,
        _prefix_digest=prefix_hash.hexdigest(),
        source_suffix=source_suffix or "",
    )


def plan_boundary_file(
    path: str | Path,
    payload: str,
    *,
    operation: Operation,
    placement: str,
    context_byte_cap: int,
    max_payload_bytes: int = 65536,
    token_budget: Callable | None = None,
    max_input_tokens: int | None = None,
    reserve_output_tokens: int = 0,
    instruction: str = "",
    after_prologue: bool = False,
) -> BoundaryEditPlan:
    try:
        with Path(path).open("rb") as stream:
            stat = os.fstat(stream.fileno())
            return _build_plan(
                stream,
                payload,
                operation=operation,
                placement=placement,
                context_byte_cap=context_byte_cap,
                max_payload_bytes=max_payload_bytes,
                token_budget=token_budget,
                max_input_tokens=max_input_tokens,
                reserve_output_tokens=reserve_output_tokens,
                instruction=instruction,
                after_prologue=after_prologue,
                source_stat=stat,
                source_suffix=Path(path).suffix,
            )
    except FileNotFoundError as exc:
        raise AppendPlanError("Target does not exist; use create first") from exc


def plan_append_file(path, payload, *, placement="eof", tail_byte_cap=262144, **kwargs):
    return plan_boundary_file(
        path,
        payload,
        operation="append",
        placement=placement,
        context_byte_cap=tail_byte_cap,
        **kwargs,
    )


def plan_prepend_file(
    path,
    payload,
    *,
    placement="bof",
    context_byte_cap=262144,
    after_prologue=False,
    **kwargs,
):
    return plan_boundary_file(
        path,
        payload,
        operation="prepend",
        placement=placement,
        context_byte_cap=context_byte_cap,
        after_prologue=after_prologue,
        **kwargs,
    )


def _plan_text(text, payload, operation, cap, kwargs):
    raw = text.encode("utf-8")
    if len(raw) > cap:
        raise AppendPlanError("Text source exceeds configured byte limit")
    options = dict(kwargs)
    placement = options.pop("placement", "eof" if operation == "append" else "bof")
    options.setdefault("max_payload_bytes", 65536)
    options.setdefault("instruction", "")
    options.setdefault("after_prologue", False)
    options.setdefault("max_input_tokens", None)
    options.setdefault("token_budget", None)
    options.setdefault("reserve_output_tokens", 0)
    options.setdefault("context_byte_cap", max(cap, 1))
    if options.keys() - {
        "max_payload_bytes",
        "instruction",
        "after_prologue",
        "max_input_tokens",
        "token_budget",
        "reserve_output_tokens",
        "context_byte_cap",
    }:
        raise TypeError(f"Unexpected planner options: {', '.join(options)}")
    return _build_plan(
        BytesIO(raw),
        payload,
        operation=operation,
        placement=placement,
        context_byte_cap=options["context_byte_cap"],
        max_payload_bytes=options["max_payload_bytes"],
        token_budget=options["token_budget"],
        max_input_tokens=options["max_input_tokens"],
        reserve_output_tokens=options["reserve_output_tokens"],
        instruction=options["instruction"],
        after_prologue=options["after_prologue"],
        source_stat=None,
    )


def plan_append_text(text, payload, *, max_source_bytes=262144, **kwargs):
    return _plan_text(text, payload, "append", max_source_bytes, kwargs)


def plan_prepend_text(text, payload, *, max_source_bytes=262144, **kwargs):
    return _plan_text(text, payload, "prepend", max_source_bytes, kwargs)
