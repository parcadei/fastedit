"""Issue 35: --snippet-is-literal must beat the @path form; --replace must warn
when it silently drops decorator-like lines above the symbol line."""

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


def test_literal_snippet_starting_with_at_is_not_read_as_path(tmp_path: Path):
    """--snippet-is-literal with text starting with @ writes that text verbatim."""
    target = tmp_path / "b.py"
    target.write_text("def test_a():\n    x = 1\n", encoding="utf-8")
    snippet = "@pytest.mark.slow\ndef test_a():\n    x = 2"
    r = run_cli(
        "edit", str(target), "--replace", "test_a",
        "--snippet", snippet, "--snippet-is-literal", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert target.read_text(encoding="utf-8") == snippet + "\n"


def test_at_file_snippet_without_literal_flag_still_reads_file(tmp_path: Path):
    """--snippet @file without the literal flag still reads the file."""
    target = tmp_path / "b.py"
    target.write_text("def test_a():\n    x = 1\n", encoding="utf-8")
    snip = tmp_path / "snip.txt"
    snip.write_text("def test_a():\n    x = 2\n", encoding="utf-8")
    r = run_cli(
        "edit", str(target), "--replace", "test_a",
        "--snippet", f"@{snip}", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert target.read_text(encoding="utf-8") == "def test_a():\n    x = 2\n"


def test_create_content_is_literal_keeps_at_text(tmp_path: Path):
    """create --content-is-literal --content "@x" writes the text @x."""
    target = tmp_path / "out.txt"
    r = run_cli(
        "create", str(target), "--content", "@x", "--content-is-literal",
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    # Issue 37: literal --content is inline text, so it gets one final newline.
    assert target.read_text(encoding="utf-8") == "@x\n"


DECORATED = "@pytest.mark.slow  # slow\ndef test_a():\n    x = 1\n"


def test_replace_dropping_decorator_warns(tmp_path: Path):
    """Replacing a decorated function with an undecorated snippet warns, naming the dropped decorator."""
    target = tmp_path / "b.py"
    target.write_text(DECORATED, encoding="utf-8")
    r = run_cli(
        "edit", str(target), "--replace", "test_a",
        "--snippet", "def test_a():\n    x = 2", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert "@pytest.mark.slow" not in target.read_text(encoding="utf-8")
    assert "Warning" in r.stderr
    assert "@pytest.mark.slow  # slow" in r.stderr


def test_replace_restating_decorator_does_not_warn(tmp_path: Path):
    """Replacing a decorated function with a snippet that restates the decorator prints no warning."""
    target = tmp_path / "b.py"
    target.write_text(DECORATED, encoding="utf-8")
    r = run_cli(
        "edit", str(target), "--replace", "test_a",
        "--snippet", "@pytest.mark.slow  # slow\ndef test_a():\n    x = 2",
        "--snippet-is-literal", cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert "@pytest.mark.slow  # slow" in target.read_text(encoding="utf-8")
    assert "Warning" not in r.stderr
