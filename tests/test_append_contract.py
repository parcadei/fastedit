from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.llm
@pytest.mark.parametrize(
    ("operation", "original", "content", "expected"),
    [
        ("append", b"# Notes\n\n- one\n", "- two", b"# Notes\n\n- one\n- two\n"),
        ("prepend", b"existing\n", "intro", b"intro\nexisting\n"),
        ("append", b"\xef\xbb\xbfalpha\r\nbeta\r\n", "gamma", b"\xef\xbb\xbfalpha\r\nbeta\r\ngamma\r\n"),
        ("prepend", b"existing without newline", "intro", b"intro\nexisting without newline"),
    ],
)
def test_boundary_cli_preserves_exact_file_bytes(
    tmp_path: Path, operation: str, original: bytes, content: str, expected: bytes
) -> None:
    target = tmp_path / "notes.md"
    target.write_bytes(original)
    env = os.environ.copy()
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(tmp_path)
    env["HF_HOME"] = str(tmp_path / "hf")
    env["FASTEDIT_HUB_DIR"] = str(tmp_path / "hub")
    env["FASTEDIT_BACKUP_DIR"] = str(tmp_path / "backups")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fastedit",
            operation,
            str(target),
            "--content",
            content,
            "--cache-dir",
            str(tmp_path / "model-cache"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert target.read_bytes() == expected
