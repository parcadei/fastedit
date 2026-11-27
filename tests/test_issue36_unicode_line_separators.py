"""Issue 36: only CRLF, LF and a bare CR end a line; U+2028, U+2029, U+0085, FF are content.

Expected bytes are written by hand. The splitter unit tests pin the contract;
the CLI tests show that --lines and --replace address the same lines as
grep and tree-sitter (which count LF only). Separators are built with chr()
so no raw U+2028 or U+2029 sits in this source file.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from fastedit.split_join import (
    split_by_lines,
    split_lines,
    split_lines_keepends,
    split_markdown_headings,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LS = chr(0x2028)

SEPARATORS = [
    pytest.param(chr(0x2028), id="U+2028"),
    pytest.param(chr(0x2029), id="U+2029"),
    pytest.param(chr(0x85), id="U+0085"),
    pytest.param(chr(0x0C), id="FF"),
    pytest.param(chr(0x0B), id="VT"),
    pytest.param(chr(0x1C), id="FS"),
]


def run_cli(*args: str, cwd: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "fastedit", *args],
        capture_output=True, text=True, timeout=60, env=env, check=False,
        cwd=str(cwd),
    )


def test_splitter_keeps_only_crlf_lf_cr_as_terminators():
    """split_lines_keepends breaks on CRLF, LF and bare CR only."""
    assert split_lines_keepends("a\r\nb\nc\rd") == ["a\r\n", "b\n", "c\r", "d"]


def test_splitter_matches_splitlines_on_ordinary_text():
    """split_lines_keepends equals str.splitlines(keepends=True) when no exotic separator is present."""
    for text in ["", "a", "a\n", "a\n\n", "\n", "a\r\n\r\nb", "x\ry\r\r\nz\n"]:
        assert split_lines_keepends(text) == text.splitlines(keepends=True)
        assert split_lines(text) == text.splitlines()


@pytest.mark.parametrize("sep", SEPARATORS)
def test_splitter_treats_other_separators_as_content(sep: str):
    """A U+2028-style separator stays inside its line."""
    text = f"a{sep}b\nc\n"
    assert split_lines_keepends(text) == [f"a{sep}b\n", "c\n"]
    assert split_lines(text) == [f"a{sep}b", "c"]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_lines_replace_counts_like_grep(tmp_path: Path, sep: str):
    """--lines 3:3 changes the third LF-counted line when line 2 holds a separator."""
    f = tmp_path / "a.py"
    f.write_bytes(f"a = 1\ns = \"x{sep}y\"\nb = 2\nc = 3\n".encode())
    r = run_cli("edit", str(f), "--lines", "3:3", "--snippet", "b = 20", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == f"a = 1\ns = \"x{sep}y\"\nb = 20\nc = 3\n".encode()


def test_replace_symbol_below_separator_line_edits_right_lines(tmp_path: Path):
    """--replace of a function defined below a U+2028 line edits that function, not a neighbour."""
    f = tmp_path / "m.py"
    head = f"# note{LS}still the first comment\n\n\ndef first():\n    return 1\n\n\n"
    f.write_bytes((head + "def second():\n    return 2\n").encode())
    r = run_cli(
        "edit", str(f), "--replace", "second",
        "--snippet", "def second():\n    return 3", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == (head + "def second():\n    return 3\n").encode()


def test_insert_after_literal_below_separator_line(tmp_path: Path):
    """--insert-after addresses the LF-counted line after a U+2028 line."""
    f = tmp_path / "a.txt"
    f.write_bytes(f"x{LS}y\nmid\nend\n".encode())
    r = run_cli("edit", str(f), "--insert-after", "mid", "--snippet", "new", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == f"x{LS}y\nmid\nnew\nend\n".encode()


def test_read_reports_grep_line_count(tmp_path: Path):
    """fastedit read reports the LF-counted number of lines."""
    f = tmp_path / "a.py"
    f.write_bytes(f"a = 1\ns = \"x{LS}y\"\nb = 2\nc = 3\n".encode())
    r = run_cli("read", str(f), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "(4 lines" in r.stdout


def test_bare_cr_file_lines_replace(tmp_path: Path):
    """Bare-CR file: replacing the middle line keeps CR-only endings."""
    f = tmp_path / "a.txt"
    f.write_bytes(b"a\rb\rc")
    r = run_cli("edit", str(f), "--lines", "2:2", "--snippet", "B", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"a\rB\rc"


def test_diff_hunk_counts_lines_like_grep(tmp_path: Path):
    """fastedit diff numbers the hunk with LF-counted lines when a line holds U+2028."""
    f = tmp_path / "a.py"
    f.write_bytes(f"a = 1\ns = \"x{LS}y\"\nb = 2\nc = 3\n".encode())
    r = run_cli("edit", str(f), "--lines", "3:3", "--snippet", "b = 20", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    d = run_cli("diff", str(f), cwd=tmp_path)
    assert d.returncode == 0, d.stderr
    assert "@@ -1,4 +1,4 @@" in d.stdout
    assert "-b = 2" in d.stdout and "+b = 20" in d.stdout


def test_delete_symbol_below_separator_line_removes_only_that_symbol(tmp_path: Path):
    """delete cuts by tree-sitter rows: a U+2028 line above must not shift the cut."""
    f = tmp_path / "m.py"
    head = f"# note{LS}still the first comment\n\n\ndef first():\n    return 1\n"
    f.write_bytes((head + "\n\ndef second():\n    return 2\n").encode())
    r = run_cli("delete", str(f), "second", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    text = f.read_bytes().decode()
    assert text.startswith(head)
    assert "second" not in text and "return 2" not in text


def test_move_symbol_below_separator_line_keeps_both_bodies(tmp_path: Path):
    """move splices by tree-sitter rows: a U+2028 line above must not shift the spans."""
    f = tmp_path / "m.py"
    head = f"# note{LS}still the first comment\n\n\n"
    f.write_bytes((head + "def first():\n    return 1\n\n\ndef second():\n    return 2\n").encode())
    r = run_cli("move", str(f), "first", "--after", "second", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    text = f.read_bytes().decode()
    assert text.startswith(head)
    assert text.count("def first():\n    return 1\n") == 1
    assert text.count("def second():\n    return 2\n") == 1
    assert text.index("def second") < text.index("def first")


def test_split_by_lines_counts_like_grep():
    """split --lines chunks by LF-counted lines; a U+2028 inside a line is content."""
    text = f"a\nx{LS}y\nc\nd\n"
    assert split_by_lines(text, 2) == [f"a\nx{LS}y\n", "c\nd\n"]


def test_split_markdown_headings_ignores_heading_text_after_a_separator():
    """A heading marker that follows U+2028 inside a line does not start a chunk."""
    text = f"# T\n\npara{LS}## not a heading\n\n## Real\nbody\n"
    assert split_markdown_headings(text, 2) == [
        f"# T\n\npara{LS}## not a heading\n\n",
        "## Real\nbody\n",
    ]
