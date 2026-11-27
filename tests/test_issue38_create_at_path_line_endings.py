"""Issue 38: create --content @path and an auto-read path keep the line endings of the named file.

Path.read_text applied universal newlines, so CRLF and a bare CR became LF, while
--content-file kept the bytes. Edit snippets keep the translation: the hermetic
line primitives split a snippet on the line ending of the target file.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_cli(*args: str, cwd: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "fastedit", *args],
        capture_output=True, text=True, timeout=120, env=env, check=False,
        cwd=str(cwd),
    )


@pytest.mark.parametrize(
    "data", [b"a\r\nb", b"a\r\nb\r\n", b"a\rb\r"], ids=["crlf", "crlf-final", "bare-cr"],
)
def test_at_path_content_keeps_the_bytes(tmp_path: Path, data: bytes):
    """create --content @path writes the same bytes as --content-file."""
    src = tmp_path / "src.txt"
    src.write_bytes(data)
    r = run_cli("create", str(tmp_path / "at.txt"), "--content", f"@{src}", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    r2 = run_cli("create", str(tmp_path / "cf.txt"), "--content-file", str(src), cwd=tmp_path)
    assert r2.returncode == 0, r2.stderr
    assert (tmp_path / "at.txt").read_bytes() == data
    assert (tmp_path / "cf.txt").read_bytes() == data
    # Every case holds two lines; a bare-CR file used to be counted as one.
    assert "(2 lines)" in r.stdout
    assert "(2 lines)" in r2.stdout


def test_auto_read_path_content_keeps_the_bytes(tmp_path: Path):
    """create --content naming an existing CRLF file writes its bytes unchanged."""
    src = tmp_path / "src.txt"
    src.write_bytes(b"a\r\nb\r\n")
    r = run_cli("create", str(tmp_path / "out.txt"), "--content", str(src), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "out.txt").read_bytes() == b"a\r\nb\r\n"


def test_snippet_at_path_into_an_lf_file_stays_lf(tmp_path: Path):
    """An edit snippet read from a CRLF file still lands as LF in an LF file."""
    f = tmp_path / "t.txt"
    f.write_bytes(b"a\nb\nc\n")
    snip = tmp_path / "snip.txt"
    snip.write_bytes(b"B\r\n")
    r = run_cli("edit", str(f), "--lines", "2:2", "--snippet", f"@{snip}", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f.read_bytes() == b"a\nB\nc\n"
