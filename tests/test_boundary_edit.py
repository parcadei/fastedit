from __future__ import annotations

import os

import pytest

from fastedit.inference.boundary_edit import edit_boundary


@pytest.fixture
def target(tmp_path):
    path = tmp_path / "source.txt"
    path.write_bytes(b"base\n")
    return path


def test_append_and_prepend_exact_bytes(target):
    result = edit_boundary(target, "tail", "append")
    assert result.inserted == b"tail\n"
    assert target.read_bytes() == b"base\ntail\n"

    edit_boundary(target, "head", "prepend")
    assert target.read_bytes() == b"head\nbase\ntail\n"


def test_crlf_bom_and_mode(target):
    target.write_bytes(b"\xef\xbb\xbfbase\r\n")
    target.chmod(0o640)
    edit_boundary(target, "tail", "append")
    assert target.read_bytes() == b"\xef\xbb\xbfbase\r\ntail\r\n"
    assert os.stat(target).st_mode & 0o777 == 0o640


def test_rejects_unsupported_json_placement(target):
    before = target.read_bytes()
    with pytest.raises(ValueError):
        edit_boundary(target, "\"x\": 1", "append", placement="json-object")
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
        edit_boundary(path, payload, "append")
    assert path.read_bytes() == original


def test_closed_markdown_fence_allowed(tmp_path):
    path = tmp_path / "ok.md"
    path.write_bytes(b"body\n")
    edit_boundary(path, "```python\ncode\n```", "append")
    assert path.read_bytes() == b"body\n```python\ncode\n```\n"


def test_file_ending_inside_open_fence_refused(tmp_path):
    path = tmp_path / "open.md"
    original = b"# T\n\n```\ncode\n"
    path.write_bytes(original)
    with pytest.raises(ValueError, match="file ends inside an unclosed code fence"):
        edit_boundary(path, "x", "append")
    assert path.read_bytes() == original


def test_preexisting_python_syntax_error_preserved(tmp_path):
    path = tmp_path / "existing.py"
    original = b"if True print('broken')\n"
    path.write_bytes(original)
    edit_boundary(path, "value = 1", "append")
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
        edit_boundary(path, "value = 2", "append")

    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "parser crashed"
    assert path.read_bytes() == original
