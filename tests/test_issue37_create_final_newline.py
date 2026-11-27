"""Issue 37: inline create --content gets one final newline; content read from a file or stdin gets none.

The CRLF-to-LF translation of `--content @path` is a separate bug (issue 38), so
the @path tests here use content with no line ending at all.

Expected bytes are written by hand. Each test runs the real CLI in a
subprocess; conftest points FASTEDIT_BACKUP_DIR at a tmp dir and the
subprocess inherits it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, cwd: Path, stdin: bytes | None = None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "fastedit", *args],
        input=stdin, capture_output=True, timeout=60, env=env, check=False,
        cwd=str(cwd),
    )


def test_issue_reproducer_ends_with_newline_and_counts_two_lines(tmp_path: Path):
    """The two-line inline --content from the issue gets a final LF; the report still says 2 lines."""
    f = tmp_path / "probe.md"
    r = run_cli("create", str(f), "--content", "line one\nline two", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"line one\nline two\n"
    assert b"(2 lines)" in r.stdout


def test_inline_crlf_content_gets_crlf_terminator(tmp_path: Path):
    """Inline text that uses CRLF is terminated with CRLF, not LF."""
    f = tmp_path / "a.txt"
    r = run_cli("create", str(f), "--content", "a\r\nb", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"a\r\nb\r\n"


def test_inline_content_already_terminated_is_unchanged(tmp_path: Path):
    """Inline text that already ends with a newline gets no second one."""
    f = tmp_path / "a.txt"
    r = run_cli("create", str(f), "--content", "x\n", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"x\n"


def test_literal_inline_content_is_terminated(tmp_path: Path):
    """--content-is-literal text is inline text, so it gets the final newline too."""
    f = tmp_path / "a.txt"
    r = run_cli(
        "create", str(f), "--content-is-literal", "--content", "@not-a-path", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"@not-a-path\n"


def test_at_path_content_gets_no_newline_added(tmp_path: Path):
    """--content @path writes the text of that file; no newline is added."""
    src = tmp_path / "src.txt"
    src.write_bytes(b"no newline")
    f = tmp_path / "out.txt"
    r = run_cli("create", str(f), "--content", f"@{src}", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"no newline"


def test_auto_read_path_content_gets_no_newline_added(tmp_path: Path):
    """--content naming an existing file writes its text; no newline is added."""
    src = tmp_path / "src.txt"
    src.write_bytes(b"no newline")
    f = tmp_path / "out.txt"
    r = run_cli("create", str(f), "--content", str(src), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"no newline"


def test_content_file_stays_byte_exact(tmp_path: Path):
    """--content-file copies the bytes of that file; no newline is added."""
    src = tmp_path / "src.txt"
    src.write_bytes(b"no newline")
    f = tmp_path / "out.txt"
    r = run_cli("create", str(f), "--content-file", str(src), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"no newline"


def test_content_dash_stdin_stays_byte_exact(tmp_path: Path):
    """--content - reads piped stdin verbatim; no newline is added."""
    f = tmp_path / "out.txt"
    r = run_cli("create", str(f), "--content", "-", cwd=tmp_path, stdin=b"abc")
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"abc"


def test_content_dash_stdin_keeps_crlf_bytes(tmp_path: Path):
    """--content - writes CRLF stdin bytes unchanged and adds no newline."""
    f = tmp_path / "out.txt"
    r = run_cli("create", str(f), "--content", "-", cwd=tmp_path, stdin=b"a\r\nb")
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"a\r\nb"


def test_plain_stdin_stays_byte_exact(tmp_path: Path):
    """With no content flag, piped stdin is written verbatim; no newline is added."""
    f = tmp_path / "out.txt"
    r = run_cli("create", str(f), cwd=tmp_path, stdin=b"abc")
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"abc"
