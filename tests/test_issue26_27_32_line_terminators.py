"""Issues 26, 27, 32: hermetic line primitives and line terminators.

Expected bytes are written by hand. Covers: blank anchor line must not glue a
newline into the inherited indent (32 R1/R2), exactly ONE final terminator of
the snippet is structure and any further one is content (32 R3), insertion
after an unterminated last line (27), and an explicitly terminated snippet
landing at end of file (26).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, cwd: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "fastedit", *args],
        capture_output=True, text=True, timeout=60, env=env, check=False,
        cwd=str(cwd),
    )


def _write(tmp_path: Path, name: str, data: bytes) -> Path:
    target = tmp_path / name
    target.write_bytes(data)
    return target


# ---------------------------------------------------------------- issue 32


def test_lines_replace_blank_anchor_inherits_nothing(tmp_path: Path):
    """32 R1: --lines on a range starting at a blank line does not glue a newline before the snippet."""
    f = _write(tmp_path, "a.txt", b"# T\n\n\nNote line\nnext\n")
    r = run_cli("edit", str(f), "--lines", "3:4", "--snippet", "Note line", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"# T\n\nNote line\nnext\n"


def test_lines_replace_blank_anchor_message_counts_written_lines(tmp_path: Path):
    """32 R2: the success message counts the written lines and does not claim indentation inheritance."""
    f = _write(tmp_path, "a.txt", b"# T\n\n\nNote line\nnext\n")
    r = run_cli("edit", str(f), "--lines", "3:4", "--snippet", "Note line X", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"# T\n\nNote line X\nnext\n"
    assert "Replaced lines 3-4 (2 line(s)) with 1 line(s)" in r.stdout
    assert "indentation inherited" not in r.stdout


def test_lines_replace_keeps_intended_trailing_blank_line(tmp_path: Path):
    """32 R3: a snippet ending in two terminators keeps one blank line."""
    f = _write(tmp_path, "a.txt", b"x\n}\ny\n")
    r = run_cli(
        "edit", str(f), "--lines", "2:2", "--snippet-is-literal",
        "--snippet", "}\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\n}\n\ny\n"


def test_insert_after_keeps_intended_trailing_blank_line(tmp_path: Path):
    """32 R3: insert-after with a snippet ending in two terminators keeps one blank line."""
    f = _write(tmp_path, "a.txt", b"x\n}\ny\n")
    r = run_cli(
        "edit", str(f), "--insert-after", "}", "--snippet-is-literal",
        "--snippet", "new\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\n}\nnew\n\ny\n"


def test_replace_literal_keeps_intended_trailing_blank_line(tmp_path: Path):
    """32 R3: replace-literal with a snippet ending in two terminators keeps one blank line."""
    f = _write(tmp_path, "a.txt", b"x\n}\ny\n")
    r = run_cli(
        "edit", str(f), "--replace-literal", "}", "--snippet-is-literal",
        "--snippet", "}\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\n}\n\ny\n"


def test_blank_only_snippet_inserts_a_blank_line(tmp_path: Path):
    """32: a snippet that is only a terminator inserts one blank line instead of being refused as empty."""
    f = _write(tmp_path, "a.txt", b"x\ny\n")
    r = run_cli(
        "edit", str(f), "--insert-after", "x", "--snippet-is-literal",
        "--snippet", "\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\n\ny\n"


def test_indented_anchor_still_inherits_indentation(tmp_path: Path):
    """22: a column-0 snippet after an indented anchor inherits the anchor indentation."""
    f = _write(tmp_path, "a.py", b"def f():\n    a = 1\n    b = 2\n")
    r = run_cli("edit", str(f), "--insert-after", "a = 1", "--snippet", "z = 3", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"def f():\n    a = 1\n    z = 3\n    b = 2\n"
    assert "indentation inherited" in r.stdout


# ---------------------------------------------------------------- issue 27


def test_insert_after_unterminated_last_line_unterminated_snippet(tmp_path: Path):
    """27: insert after an unterminated last line gives the anchor a terminator, not a glued line."""
    f = _write(tmp_path, "a.md", b"# T\n\nbody")
    r = run_cli("edit", str(f), "--insert-after", "body", "--snippet", "more", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"# T\n\nbody\nmore"


def test_insert_after_unterminated_last_line_terminated_snippet(tmp_path: Path):
    """27 plus 26: an explicitly terminated snippet at end of file leaves one final terminator."""
    f = _write(tmp_path, "a.md", b"# T\n\nbody")
    r = run_cli("edit", str(f), "--insert-after", "body", "--snippet", "more\n", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"# T\n\nbody\nmore\n"


def test_insert_after_unterminated_last_line_txt(tmp_path: Path):
    """27: the same fix applies to a plain text file."""
    f = _write(tmp_path, "a.txt", b"x\ny")
    r = run_cli("edit", str(f), "--insert-after", "y", "--snippet", "z", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\ny\nz"


# ---------------------------------------------------------------- issue 26


def test_replace_literal_last_line_terminated_snippet_adds_final_newline(tmp_path: Path):
    """26: an explicitly terminated snippet replacing the unterminated last line ends the file with one terminator."""
    f = _write(tmp_path, "a.txt", b"line one\nline two")
    r = run_cli(
        "edit", str(f), "--replace-literal", "line two", "--snippet", "line two\n",
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"line one\nline two\n"


def test_lines_replace_last_line_terminated_snippet_adds_final_newline(tmp_path: Path):
    """26: --lines whose TO is the last line follows the same decision."""
    f = _write(tmp_path, "a.txt", b"line one\nline two")
    r = run_cli(
        "edit", str(f), "--lines", "2:2", "--snippet", "line two\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"line one\nline two\n"


def test_lines_replace_unterminated_snippet_stays_noop(tmp_path: Path):
    """26: an unterminated snippet identical to an unterminated last line is still refused as a no-op."""
    f = _write(tmp_path, "a.txt", b"line one\nline two")
    r = run_cli("edit", str(f), "--lines", "2:2", "--snippet", "line two", cwd=tmp_path)
    assert r.returncode != 0
    assert f.read_bytes() == b"line one\nline two"


def test_last_line_replace_keeps_exactly_one_final_newline(tmp_path: Path):
    """26: a file with a final newline keeps exactly one after a last-line replace with an unterminated snippet."""
    f = _write(tmp_path, "a.txt", b"line one\nline two\n")
    r = run_cli("edit", str(f), "--lines", "2:2", "--snippet", "changed", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"line one\nchanged\n"


# ---------------------------------------------------------------- CRLF


def test_crlf_insert_after_round_trips(tmp_path: Path):
    """CRLF file: insert-after writes CRLF for every produced line."""
    f = _write(tmp_path, "a.txt", b"a\r\nb\r\nc\r\n")
    r = run_cli("edit", str(f), "--insert-after", "b", "--snippet", "x\ny", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"a\r\nb\r\nx\r\ny\r\nc\r\n"


def test_crlf_replace_literal_round_trips(tmp_path: Path):
    """CRLF file: replace-literal writes CRLF for every produced line."""
    f = _write(tmp_path, "a.txt", b"a\r\nb\r\nc\r\n")
    r = run_cli("edit", str(f), "--replace-literal", "b", "--snippet", "x\ny", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"a\r\nx\r\ny\r\nc\r\n"


def test_crlf_lines_replace_round_trips_with_trailing_blank(tmp_path: Path):
    """CRLF file: --lines replace keeps CRLF and an intended trailing blank line."""
    f = _write(tmp_path, "a.txt", b"a\r\nb\r\nc\r\n")
    r = run_cli(
        "edit", str(f), "--lines", "2:2", "--snippet-is-literal",
        "--snippet", "x\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"a\r\nx\r\n\r\nc\r\n"


def test_eof_two_terminators_on_unterminated_file_keep_blank_line(tmp_path: Path):
    """Decision D: the file ends exactly as the snippet ends, trailing blank line included (unterminated file)."""
    f = _write(tmp_path, "a.txt", b"x\n}")
    r = run_cli(
        "edit", str(f), "--lines", "2:2", "--snippet-is-literal",
        "--snippet", "}\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\n}\n\n"


def test_eof_two_terminators_on_terminated_file_keep_blank_line(tmp_path: Path):
    """Decision D on a file that already ends with a newline: the intended blank line is kept."""
    f = _write(tmp_path, "a.txt", b"x\n}\n")
    r = run_cli(
        "edit", str(f), "--lines", "2:2", "--snippet-is-literal",
        "--snippet", "}\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\n}\n\n"


def test_eof_insert_after_two_terminators_keeps_blank_line(tmp_path: Path):
    """Decision D through insert-after on an unterminated last line."""
    f = _write(tmp_path, "a.txt", b"x\ny")
    r = run_cli(
        "edit", str(f), "--insert-after", "y", "--snippet-is-literal",
        "--snippet", "z\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\ny\nz\n\n"


def test_eof_unterminated_snippet_keeps_unterminated_file(tmp_path: Path):
    """An unterminated snippet at the end of an unterminated file leaves the file unterminated."""
    f = _write(tmp_path, "a.txt", b"x\n}")
    r = run_cli("edit", str(f), "--lines", "2:2", "--snippet", "y", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\ny"


def test_crlf_eof_two_terminators_on_unterminated_file_keep_blank_line(tmp_path: Path):
    """Decision D with CRLF: the file ends exactly as the snippet ends, in CRLF."""
    f = _write(tmp_path, "a.txt", b"x\r\n}")
    r = run_cli(
        "edit", str(f), "--lines", "2:2", "--snippet-is-literal",
        "--snippet", "}\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\r\n}\r\n\r\n"


def test_bare_cr_file_lines_replace(tmp_path: Path):
    """Bare-CR file: replacing the middle line keeps CR-only endings."""
    f = _write(tmp_path, "a.txt", b"a\rb\rc")
    r = run_cli("edit", str(f), "--lines", "2:2", "--snippet", "B", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"a\rB\rc"


def test_eof_replace_literal_two_terminators_keeps_blank_line(tmp_path: Path):
    """Decision D through replace-literal on the last line of an unterminated file."""
    f = _write(tmp_path, "a.txt", b"x\n}")
    r = run_cli(
        "edit", str(f), "--replace-literal", "}", "--snippet-is-literal",
        "--snippet", "}\n\n", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\n}\n\n"
