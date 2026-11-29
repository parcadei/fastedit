"""append/prepend are hermetic: exact bytes, zero model tokens (issues 25, 29, 30, 31)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from fastedit.cli import main

GOLDEN = Path(__file__).parent / "golden" / "append_hermetic"
FENCE = b"`" * 3


def _run(monkeypatch, capsys, *argv: str) -> tuple[int, str, str]:
    """Run the real CLI entry point in-process; return (exit code, stdout, stderr)."""
    monkeypatch.setattr(sys, "argv", ["fastedit", *argv])
    code = 0
    try:
        main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture(autouse=True)
def _no_model(monkeypatch):
    """No model is configured for any test in this file."""
    monkeypatch.delenv("FASTEDIT_MODEL_PATH", raising=False)


def test_boundary_path_has_no_model_worker():
    """append/prepend cannot reach a model: the worker modules are gone (TRDD-2DHO00TW)."""
    import importlib.util

    from fastedit.inference import boundary_edit

    assert not hasattr(boundary_edit, "_model_candidate")
    assert not hasattr(boundary_edit, "supervised_call")
    for gone in ("boundary_model", "supervised_worker", "boundary_merge", "boundary_transport"):
        assert importlib.util.find_spec(f"fastedit.inference.{gone}") is None, gone


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """Run every test from its own empty directory.

    A --content value that names an existing file is auto-read from that
    file (the documented path form), so a stray file named "x" in the
    caller's working directory silently replaced the payload "x" and failed
    three cases when the suite ran from /tmp. Relative names must never
    resolve outside the test.
    """
    monkeypatch.chdir(tmp_path)


R5_CODE = b"".join(b"line %02d " % n + b"x" * 50 + b"\n" for n in range(1, 19))
R5_ORIGINAL = (
    b"# Evidence note\n\nIntro paragraph.\n\n" + FENCE + b"\n" + R5_CODE + FENCE + b"\n"
    b"\n## After\n\nclosing text a\n\nclosing text b\nlast line\n"
)


@pytest.mark.parametrize(
    ("name", "original", "payload", "expected"),
    [
        ("probe.md", b"# Notes\n\n- one\n", "- two", b"# Notes\n\n- one\n- two\n"),
        (
            "m.md",
            b"# T\n\n" + FENCE + b"\ncode\n" + FENCE + b"\n\nafter\n",
            "one more line",
            b"# T\n\n" + FENCE + b"\ncode\n" + FENCE + b"\n\nafter\none more line\n",
        ),
        (
            "m.md",
            b"# T\n\n" + FENCE + b"\ncode\n" + FENCE + b"\n\nafter\n",
            "\nnew para\n",
            b"# T\n\n" + FENCE + b"\ncode\n" + FENCE + b"\n\nafter\n\nnew para\n",
        ),
        (
            "m3.md",
            b"# T\n\n" + FENCE + b"\n x `y` \n" + FENCE + b"\n\nafter\n",
            "x",
            b"# T\n\n" + FENCE + b"\n x `y` \n" + FENCE + b"\n\nafter\nx\n",
        ),
        (
            "m4.txt",
            b"plain\n" + FENCE + b"\ncode\n" + FENCE + b"\n",
            "x",
            b"plain\n" + FENCE + b"\ncode\n" + FENCE + b"\nx\n",
        ),
        ("r5.md", R5_ORIGINAL, "\nA new paragraph.\n", R5_ORIGINAL + b"\nA new paragraph.\n"),
        ("nonl.md", b"- one", "- two", b"- one\n- two"),
        ("crlf.md", b"alpha\r\nbeta\r\n", "gamma", b"alpha\r\nbeta\r\ngamma\r\n"),
        ("trail.txt", b"old  \n", "new  ", b"old  \nnew\n"),
    ],
    ids=["25-probe", "30-R1", "30-R2", "30-R3", "30-R4", "30-R5", "nofinalnl", "crlf", "trailing-ws"],
)
def test_append_exact_bytes(tmp_path, monkeypatch, capsys, name, original, payload, expected):
    """append lands the payload after the last line, byte for byte, with no model."""
    target = tmp_path / name
    target.write_bytes(original)
    code, out, err = _run(monkeypatch, capsys, "append", str(target), "--content", payload)
    assert code == 0, err
    assert target.read_bytes() == expected
    assert out.startswith("Appended ") and f" line(s) to {target}. latency: 0ms, 0 tok/s, 0 tokens" in out


def test_append_success_line_counts_lines(tmp_path, monkeypatch, capsys):
    """The success line names the number of appended lines and the zero-token latency."""
    target = tmp_path / "probe.md"
    target.write_bytes(b"# Notes\n\n- one\n")
    code, out, err = _run(monkeypatch, capsys, "append", str(target), "--content", "- two")
    assert code == 0, err
    assert out.strip() == f"Appended 1 line(s) to {target}. latency: 0ms, 0 tok/s, 0 tokens"

def test_append_success_line_counts_payload_lines_only(tmp_path, monkeypatch, capsys):
    """The count excludes the separator newline added to an unterminated last line; blank payload lines count."""
    unterminated = tmp_path / "nonl.md"
    unterminated.write_bytes(b"- one")
    code, out, err = _run(monkeypatch, capsys, "append", str(unterminated), "--content", "- two")
    assert code == 0, err
    assert out.startswith(f"Appended 1 line(s) to {unterminated}. ")
    blank_first = tmp_path / "b.md"
    blank_first.write_bytes(b"one\n")
    code, out, err = _run(monkeypatch, capsys, "append", str(blank_first), "--content", "\nnew para\n")
    assert code == 0, err
    assert out.startswith(f"Appended 2 line(s) to {blank_first}. ")


def test_prepend_exact_bytes_and_success_line(tmp_path, monkeypatch, capsys):
    """prepend puts the payload first and reports Prepended with the zero-token latency."""
    target = tmp_path / "p.txt"
    target.write_bytes(b"body\n")
    code, out, err = _run(monkeypatch, capsys, "prepend", str(target), "--content", "head")
    assert code == 0, err
    assert target.read_bytes() == b"head\nbody\n"
    assert out.strip() == f"Prepended 1 line(s) to {target}. latency: 0ms, 0 tok/s, 0 tokens"


def test_append_issue29_multibyte_list(tmp_path, monkeypatch, capsys):
    """43-line em-dash list: the appended line follows the last line (issue 29)."""
    original = (GOLDEN / "issue29_synth.md").read_bytes()
    assert len(original) == 7160
    target = tmp_path / "synth.md"
    target.write_bytes(original)
    code, _, err = _run(monkeypatch, capsys, "append", str(target), "--content", "- [X](x.md) — y")
    assert code == 0, err
    assert target.read_bytes() == original + "- [X](x.md) — y\n".encode()


def test_append_issue31_long_payload(tmp_path, monkeypatch, capsys):
    """A 2 KB, 7-line payload is appended whole; trailing spaces of added lines are stripped (issue 31)."""
    original = (GOLDEN / "issue31_syn.md").read_bytes()
    payload_file = GOLDEN / "issue31_payload.txt"
    payload_lines = payload_file.read_bytes().split(b"\n")
    assert len(original) == 1537 and len(payload_file.read_bytes()) == 2014 and len(payload_lines) == 7
    assert payload_lines[3].endswith(b" ")
    expected = original + b"\n".join(line.rstrip(b" ") for line in payload_lines) + b"\n"
    target = tmp_path / "syn.md"
    target.write_bytes(original)
    code, _, err = _run(monkeypatch, capsys, "append", str(target), "--content", f"@{payload_file}")
    assert code == 0, err
    assert target.read_bytes() == expected


def test_append_payload_opening_unclosed_fence_refused(tmp_path, monkeypatch, capsys):
    """A payload that opens a fence without closing it is refused and the file is unchanged."""
    target = tmp_path / "bad.md"
    original = b"body\n"
    target.write_bytes(original)
    code, _, err = _run(monkeypatch, capsys, "append", str(target), "--content", "```python\ncode")
    assert code == 1
    assert "unclosed" in err.lower()
    assert target.read_bytes() == original


def test_append_file_ending_inside_open_fence_refused(tmp_path, monkeypatch, capsys):
    """A file that really ends inside an open fence is refused with a clear message."""
    target = tmp_path / "open.md"
    original = b"# T\n\n" + FENCE + b"\ncode\n"
    target.write_bytes(original)
    code, _, err = _run(monkeypatch, capsys, "append", str(target), "--content", "x")
    assert code == 1
    assert "file ends inside an unclosed code fence; appended text would land inside it" in err
    assert target.read_bytes() == original

def test_batch_append_to_file_ending_inside_open_fence_refused(tmp_path):
    """The batch boundary path refuses an append to a file ending inside an open fence."""
    from fastedit.batch_boundary import generate_boundary_bytes

    target = tmp_path / "open.md"
    original = b"# T\n\n" + FENCE + b"\ncode\n"
    target.write_bytes(original)
    with pytest.raises(ValueError, match="file ends inside an unclosed code fence"):
        generate_boundary_bytes(original, "x", "append", target)
    assert target.read_bytes() == original


def test_append_undo_restores_original_bytes(tmp_path, monkeypatch, capsys):
    """fastedit undo restores the exact original bytes after an append."""
    target = tmp_path / "u.md"
    original = b"# Notes\n\n- one\n"
    target.write_bytes(original)
    assert _run(monkeypatch, capsys, "append", str(target), "--content", "- two")[0] == 0
    assert target.read_bytes() != original
    code, _, err = _run(monkeypatch, capsys, "undo", str(target))
    assert code == 0, err
    assert target.read_bytes() == original


def test_append_has_no_model_options(monkeypatch, capsys):
    """The model options are gone; the remaining options have real help text."""
    code, out, _ = _run(monkeypatch, capsys, "append", "--help")
    assert code == 0
    for gone in ("--model-path", "--cache-dir", "--timeout", "--max-attempts"):
        assert gone not in out
    assert "--as-last-member" in out and "JSON" in out and "__main__" in out
    code, out, _ = _run(monkeypatch, capsys, "prepend", "--help")
    assert code == 0
    assert "--after-prologue" in out and "shebang" in out and "frontmatter" in out


def test_append_txt_ending_inside_open_fence_appends(tmp_path, monkeypatch, capsys):
    """A .txt has no declared format, so a trailing open fence is plain text and the append lands after it."""
    target = tmp_path / "notes.txt"
    target.write_bytes(b"plain\n```\ncode\n")
    code, _out, err = _run(monkeypatch, capsys, "append", str(target), "--content", "x")
    assert code == 0, err
    assert target.read_bytes() == b"plain\n```\ncode\nx\n"


def test_append_python_with_unbalanced_backticks_in_string_appends(tmp_path, monkeypatch, capsys):
    """A ``` inside a Python string is not a Markdown fence, so the append is not refused."""
    target = tmp_path / "m.py"
    target.write_bytes(b'DOC = """\n```\n"""\n')
    code, _out, err = _run(monkeypatch, capsys, "append", str(target), "--content", "x = 1")
    assert code == 0, err
    assert target.read_bytes() == b'DOC = """\n```\n"""\nx = 1\n'
