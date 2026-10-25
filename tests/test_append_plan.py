from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from fastedit.inference.append_plan import (
    AppendPlanError,
    plan_append_file,
    plan_append_text,
    plan_prepend_file,
    plan_prepend_text,
)


def test_utf8_seam_crlf_bom_and_eof(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xef\xbb\xbf" + ("前" * 30).encode() + b"\r\n")
    plan = plan_append_file(path, "後", tail_byte_cap=8)
    assert plan.input_tail.decode("utf8")
    assert (
        plan.bom is True
    )  # Describes the source, even when the BOM is outside the tail.
    assert plan.eol == "\r\n"
    assert plan.final_newline
    assert plan.preserved_prefix_boundary == plan.tail_offset


def test_missing_and_empty_target(tmp_path: Path) -> None:
    with pytest.raises(AppendPlanError, match="use create first"):
        plan_append_file(tmp_path / "missing", "x")
    path = tmp_path / "empty"
    path.touch()
    plan = plan_append_file(path, "x")
    assert plan.accepted and plan.bom is False and not plan.final_newline


def test_member_opt_in_and_invalid_refusal(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text('{"a": 1}', encoding="utf8")
    with pytest.raises(AppendPlanError, match="Object payload"):
        plan_append_file(path, "not a pair", placement="as-last-member")


def test_default_json_append_refuses_closed_root_with_guidance(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text('{"a": 1}', encoding="utf8")
    with pytest.raises(AppendPlanError, match="--as-last-member"):
        plan_append_file(path, '"b": 2')


def test_default_python_append_refuses_main_guard_with_guidance(tmp_path: Path) -> None:
    path = tmp_path / "script.py"
    path.write_text('def main():\n    return 0\n\nif __name__ == "__main__":\n    main()\n', encoding="utf8")
    with pytest.raises(AppendPlanError, match="--as-last-member"):
        plan_append_file(path, "print('after guard')")


def test_default_markdown_append_allows_complete_fenced_block(tmp_path: Path) -> None:
    path = tmp_path / "document.md"
    path.write_text("# Example\n\n```python\nprint('hello')\n```\n", encoding="utf8")
    plan = plan_append_file(path, "More text")
    assert plan.accepted


def test_token_budget_includes_instruction_and_payload(tmp_path: Path) -> None:
    path = tmp_path / "x"
    path.write_text("tail", encoding="utf8")
    cb = lambda instruction, tail, payload: len(instruction) + len(tail) + len(payload)
    plan_append_file(
        path, "abc", token_budget=cb, max_input_tokens=100, reserve_output_tokens=4
    )
    with pytest.raises(AppendPlanError, match="token budget"):
        plan_append_file(
            path, "abc", token_budget=cb, max_input_tokens=10, reserve_output_tokens=4
        )


def test_text_source_hard_cap(tmp_path: Path) -> None:
    with pytest.raises(AppendPlanError, match="byte limit"):
        plan_append_text("x" * 100, "y", max_source_bytes=10)


@pytest.mark.parametrize("operation", ["append", "prepend"])
@pytest.mark.parametrize("source", ["alpha\nbeta", "alpha\r\nbeta", "alpha"])
def test_file_and_text_planners_are_equivalent(
    tmp_path: Path, operation: str, source: str
) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes(source.encode("utf-8"))
    if operation == "append":
        file_plan = plan_append_file(path, "payload")
        text_plan = plan_append_text(source, "payload")
    else:
        file_plan = plan_prepend_file(path, "payload")
        text_plan = plan_prepend_text(source, "payload")
    assert replace(file_plan, source_stat=None, source_suffix="") == text_plan


def test_prepend_insertion_never_precedes_source_bom(tmp_path: Path) -> None:
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfcontent")
    plan = plan_prepend_file(path, "new content", after_prologue=True)
    assert plan.bom
    assert plan.insertion_offset >= 3


def test_latin1_tail_decoding(tmp_path: Path) -> None:
    path = tmp_path / "latin1.txt"
    path.write_bytes(b"prefix " + "café".encode("latin-1"))
    plan = plan_append_file(path, "more", tail_byte_cap=4)
    assert plan.encoding == "latin-1"
    assert plan.input_context.decode("latin-1") == "caf\xe9"


def test_large_file_reads_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "large.txt"
    with path.open("wb") as stream:
        chunk = b"x" * (1024 * 1024)
        for _ in range(100):
            stream.write(chunk)

    original_open = Path.open
    reads: list[int] = []

    class ReadSpy:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def read(self, size=-1):
            reads.append(size)
            return self.stream.read(size)

    def open_spy(self, *args, **kwargs):
        stream = original_open(self, *args, **kwargs)
        return ReadSpy(stream) if self == path else stream

    monkeypatch.setattr(Path, "open", open_spy)
    cap = 4096
    plan = plan_append_file(path, "payload", tail_byte_cap=cap)
    assert reads
    assert all(0 <= size <= max(65536, cap) for size in reads)
    assert len(plan.input_context) <= cap


def test_prologue_shebang_and_coding_offset_is_exact(tmp_path: Path) -> None:
    path = tmp_path / "script.py"
    source = b"#!/usr/bin/env python\n# coding: utf-8\nbody\n"
    path.write_bytes(source)
    plan = plan_prepend_file(path, "insert", after_prologue=True)
    assert plan.insertion_offset == len(b"#!/usr/bin/env python\n# coding: utf-8\n")


def test_prologue_bom_and_closed_frontmatter_offset(tmp_path: Path) -> None:
    path = tmp_path / "document.md"
    source = b"\xef\xbb\xbf---\ntitle: Example\n---\nbody\n"
    path.write_bytes(source)
    plan = plan_prepend_file(path, "insert", after_prologue=True)
    assert plan.insertion_offset == len(b"\xef\xbb\xbf---\ntitle: Example\n---\n")


def test_prologue_refuses_missing_frontmatter_closer(tmp_path: Path) -> None:
    path = tmp_path / "document.md"
    path.write_bytes(b"---\ntitle: Example\nbody\n")
    with pytest.raises(AppendPlanError, match="Unterminated frontmatter"):
        plan_prepend_file(path, "insert", after_prologue=True)


def test_plain_prologue_offset_is_zero(tmp_path: Path) -> None:
    path = tmp_path / "plain.txt"
    path.write_bytes(b"plain content\n")
    plan = plan_prepend_file(path, "insert", after_prologue=True)
    assert plan.insertion_offset == 0


@pytest.mark.parametrize(
    ("source", "payload", "expected", "mode"),
    [
        ('{"a": 1}', '"b": 2', b'{"a": 1, "b": 2}', "json-object-member"),
        ("[1]", "2", b"[1, 2]", "json-array-value"),
        ('{\n  "a": 1\n}', '"b": 2', b'{\n  "a": 1,\n  "b": 2\n}', "json-object-member"),
        ('[\n  1\n]', '2', b'[\n  1,\n  2\n]', "json-array-value"),
    ],
)
def test_as_last_member_nonempty_inserts_before_closer_with_comma(
    tmp_path: Path, source: str, payload: str, expected: bytes, mode: str
) -> None:
    path = tmp_path / "data.json"
    path.write_text(source, encoding="utf-8")
    plan = plan_append_file(path, payload, placement="as-last-member")
    source_bytes = source.encode("utf-8")
    offset = len(source_bytes[:-1].rstrip())
    assert plan.insertion_offset == offset
    assert plan.placement_mode == mode
    assert (
        source_bytes[: plan.insertion_offset]
        + plan.separator
        + payload.encode()
        + source_bytes[plan.insertion_offset :]
        == expected
    )
