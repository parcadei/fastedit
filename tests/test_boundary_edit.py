from __future__ import annotations

import os

import pytest

from fastedit.inference.boundary_edit import edit_boundary
from fastedit.inference.boundary_merge import BoundaryMergeError


@pytest.fixture
def target(tmp_path):
    path = tmp_path / "source.txt"
    path.write_bytes(b"base\n")
    return path


def _generator(context, payload, operation, diagnostic):
    eol = b"\r\n" if context.endswith(b"\r\n") else b"\n"
    separator = eol if operation == "append" and context and not context.endswith((b"\n", b"\r")) else b""
    if operation == "append":
        return context + separator + payload.encode() + eol
    return payload.encode() + (eol if context else b"") + context


def test_append_and_prepend_exact_bytes(target):
    edit_boundary(target, "tail", "append", generate=_generator)
    assert target.read_bytes() == b"base\ntail\n"

    edit_boundary(target, "head", "prepend", generate=_generator)
    assert target.read_bytes() == b"head\nbase\ntail\n"


def test_rejects_bad_candidate_without_writing(target):
    before = target.read_bytes()
    with pytest.raises(BoundaryMergeError):
        edit_boundary(target, "tail", "append", generate=lambda *args: b"hallucination")
    assert target.read_bytes() == before


def test_crlf_bom_and_mode(target):
    target.write_bytes(b"\xef\xbb\xbfbase\r\n")
    target.chmod(0o640)
    edit_boundary(target, "tail", "append", generate=_generator)
    assert target.read_bytes() == b"\xef\xbb\xbfbase\r\ntail\r\n"
    assert os.stat(target).st_mode & 0o777 == 0o640


def test_rejects_unsupported_json_placement(target):
    before = target.read_bytes()
    with pytest.raises(ValueError):
        edit_boundary(target, '"x": 1', "append", placement="json-object", generate=lambda *args: b"")
    assert target.read_bytes() == before


@pytest.mark.parametrize(
    ("name", "original", "payload"),
    [
        ("bad.py", b"value = 1\n", "if True print('broken')"),
        ("bad.toml", b"key = 1\n", "key = 2"),
        ("bad.md", b"body\n", "```python\ncode"),
    ],
)
def test_rejects_new_invalid_syntax_or_unclosed_fence(tmp_path, name, original, payload):
    path = tmp_path / name
    path.write_bytes(original)
    with pytest.raises(ValueError):
        edit_boundary(path, payload, "append", generate=_generator)
    assert path.read_bytes() == original


def test_closed_markdown_fence_allowed(tmp_path):
    path = tmp_path / "ok.md"
    path.write_bytes(b"body\n")
    edit_boundary(path, "```python\ncode\n```", "append", generate=_generator)
    assert path.read_bytes() == b"body\n```python\ncode\n```\n"


def test_preexisting_python_syntax_error_preserved(tmp_path):
    path = tmp_path / "existing.py"
    original = b"if True print('broken')\n"
    path.write_bytes(original)
    edit_boundary(path, "value = 1", "append", generate=_generator)
    assert path.read_bytes() == original + b"value = 1\n"


def test_parser_crash_refuses_without_writing(tmp_path, monkeypatch):
    from fastedit.data_gen import ast_analyzer

    path = tmp_path / "existing.py"
    original = b"value = 1\n"
    path.write_bytes(original)

    def crash(*args):
        raise RuntimeError("parser crashed")

    monkeypatch.setattr(ast_analyzer, "parse_code", crash)
    with pytest.raises(ValueError, match="tree-sitter validation unavailable for python") as error:
        edit_boundary(path, "value = 2", "append", generate=_generator)

    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "parser crashed"
    assert path.read_bytes() == original
